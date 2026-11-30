"""Meetings page: recordings or transcripts -> minutes, action items, dates; to-do list and calendar on the side."""
import os
import tempfile
import pandas as pd
import streamlit as st
from src import planner
from ui.library import S, uploader, pick, kind, short_name, path_of, text_of, run_each, results
from ui import todo, agenda

SPEECH = {'lebanese': 'Lebanese (Arabic mixed with English)', 'auto': 'Detect automatically',
          'en': 'English', 'ar': 'Arabic', 'fr': 'French'}
WHISPER = {'turbo': 'Turbo: best for Arabic (1.6 GB download the first time)',
           'medium': 'Medium: good, slower', 'small': 'Small: fastest, weakest on Arabic'}


def settings():
    left, right = st.columns(2)
    speech = left.selectbox('Spoken language', SPEECH, format_func=SPEECH.get, key='meet_speech',
                            help='Lebanese mode expects Arabic mixed with English and keeps English words in English.')
    size = right.selectbox('Transcription model', WHISPER, format_func=WHISPER.get, key='meet_size')
    day = left.date_input('Meeting date', key='meet_day',
                          help='Turns "tomorrow" or "next Monday" into real dates. A date written in the transcript wins.')
    translate = right.checkbox('Translate the speech to English (uses the Medium model)', key='meet_tr')
    return {'speech': speech, 'size': size, 'translate': translate, 'day': day.isoformat()}


def transcript_of(name, how):
    if kind(name) != 'audio':
        return text_of(name)
    from src.capture import transcribe
    return transcribe(path_of(name), how['size'], how['translate'], how['speech'])['text']


def process(name, how):
    """Minutes, then tasks and dated events, which go straight onto the user's to-do list and calendar."""
    from src.minutes import generate_minutes, to_markdown, add_minutes_to_corpus
    text = transcript_of(name, how)
    meeting_id = short_name(name)
    held = planner.meeting_date(text, how['day'])
    minutes = generate_minutes(text, meeting_id, held)
    add_minutes_to_corpus(minutes)
    tasks, events, _ = planner.extract_plan(text, meeting_id, held)
    added = planner.add_items(S.user, tasks, events)
    return {'transcript': text, 'minutes': to_markdown(minutes), 'summary': minutes, 'date': held,
            'actions': tasks, 'events': events, 'added': added}


def excel_download():
    actions = [a for r in S.out.get('meeting', {}).values() for a in r.get('actions', [])]
    if not actions:
        return
    from src.excel import export_actions
    path = os.path.join(tempfile.gettempdir(), 'actions.xlsx')
    export_actions(actions, path)
    with open(path, 'rb') as f:
        st.download_button(f'Download all {len(actions)} action items (.xlsx)', f.read(), 'actions.xlsx')


@st.cache_data
def minutes_pdf(m):
    """Minutes as a PDF, made only when shown (cached per meeting)."""
    from src.minutes import to_pdf
    return to_pdf(m)


def downloads(name, r):
    """Minutes as PDF and Markdown, the meeting's dates as a calendar file, and re-adding its items."""
    mid, events = short_name(name), r.get('events', [])
    with st.container(horizontal=True):
        if 'summary' in r:
            st.download_button('Minutes (PDF)', minutes_pdf(r['summary']), f'{mid}_minutes.pdf', 'application/pdf',
                               key=f'pdf_{name}', type='primary', icon=':material/picture_as_pdf:')
        st.download_button('Minutes (.md)', r['minutes'], f'{mid}_minutes.md', key=f'md_{name}',
                           icon=':material/description:')
        st.download_button('Calendar (.ics)', planner.to_ics(planner.plan_items(r['actions'], events)), f'{mid}.ics',
                           'text/calendar', key=f'ics_{name}', icon=':material/calendar_add_on:')
        if st.button('Add to to-do list again', key=f'todo_{name}', type='tertiary', icon=':material/playlist_add:'):
            added = planner.add_items(S.user, r['actions'], events)
            st.toast(f'{added} item(s) added back to your to-do list.', icon=':material/playlist_add_check:')


def table(rows, columns, empty):
    if rows:
        st.dataframe(pd.DataFrame(rows)[columns].rename(columns=str.capitalize), hide_index=True, width='stretch')
    else:
        st.caption(empty)


SECTIONS = [('agenda', 'Agenda', ':blue[:material/list:]'), ('decisions', 'Decisions', ':green[:material/gavel:]'),
            ('open_questions', 'Open questions', ':orange[:material/help:]')]


def overview(r):
    """Agenda, decisions and open questions as three cards (older results only have the Markdown minutes)."""
    if 'summary' not in r:
        st.markdown(r['minutes'].replace('\n', '  \n'))
        return
    for col, (key, title, icon) in zip(st.columns(3), SECTIONS):
        with col.container(border=True, height='stretch'):
            st.markdown(f'{icon} **{title}**')
            st.markdown('\n'.join(f'- {x}' for x in r['summary'][key]) or '_None recorded_')


def header(r):
    """When it was held, who came, and how many actions and dates were found."""
    events, attendees = r.get('events', []), r.get('summary', {}).get('attendees', [])
    head, counts = st.columns([3, 2], vertical_alignment='center')
    head.caption(f"Held {r.get('date') or 'date not given'} · " + (', '.join(attendees) or 'attendees not named'))
    with counts.container(horizontal=True, horizontal_alignment='right'):
        st.badge(f"{len(r['actions'])} action items", icon=':material/task_alt:', color='violet')
        st.badge(f'{len(events)} dates', icon=':material/event:', color='orange')


def show(name, r):
    """One analysed meeting: overview, action items, dates and transcript in tabs, then the downloads."""
    events = r.get('events', [])
    header(r)
    tabs = st.tabs(['Overview', f"Action items ({len(r['actions'])})", f'Dates ({len(events)})', 'Transcript'])
    with tabs[0]:
        overview(r)
    with tabs[1]:
        table(r['actions'], ['owner', 'task', 'due'], 'No action items with a named owner were found.')
    with tabs[2]:
        table(events, ['date', 'time', 'title'], 'No dated events were mentioned.')
    tabs[3].markdown(r['transcript'].replace('\n', '  \n'))
    if 'added' in r:
        st.caption(f":green[:material/check_circle:] {r['added']} new item(s) went onto your to-do list and calendar.")
    downloads(name, r)


def go(page):
    S.page = page


def side_panel():
    """Live calendar and to-do list, read after any analysis so they are current."""
    mine = planner.load_items(S.user)
    with st.container(border=True, key='feed_calendar'):
        st.markdown(':blue[:material/calendar_month:] **Your calendar**')
        agenda.month_view(mine, 'side_', compact=True)
        st.button('Open calendar', key='side_open_cal', type='tertiary', icon=':material/arrow_forward:',
                  on_click=go, args=('cal',))
    with st.container(border=True, key='feed_todo'):
        st.markdown(f":violet[:material/checklist:] **To-do** · {sum(not i['done'] for i in mine)} open")
        todo.todo_view(mine, 'side_', compact=True)
        st.button('Open to-do list', key='side_open_todo', type='tertiary', icon=':material/arrow_forward:',
                  on_click=go, args=('todo',))


def page():
    main, side = st.columns([2.3, 1], gap='large')
    with main:
        with st.container(border=True):
            add, run = st.columns(2, gap='large')
            with add:
                st.markdown('**1 · Add meetings**')
                uploader('Recordings (mp3, wav, m4a), transcripts (txt, md) or PDFs', ['audio', 'text', 'pdf'], 'up_meet')
            with run:
                st.markdown('**2 · Choose meetings**')
                chosen = pick(['audio', 'text', 'pdf'], 'meet')
            st.markdown('**3 · Settings and analyse**')
            how = settings()
            go_run = st.button(f'Analyse {len(chosen)} meeting(s)', type='primary', disabled=not chosen,
                               width='stretch', icon=':material/auto_awesome:')
        if go_run:
            run_each('meeting', chosen, lambda name: process(name, how))
        for name, r in results('meeting'):
            show(name, r)
        excel_download()
    with side:
        side_panel()
