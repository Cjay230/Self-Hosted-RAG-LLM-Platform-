"""Home page in Carla's dashboard design: task cards, the violet "Ask your company's memory" banner,
and an activity feed (this session, coming up, latest meetings)."""
import os
import json
import html
import streamlit as st
from src.common import DATA
from src import accounts, planner
from ui.library import S
from ui.ask import archive

# (page, coloured Material icon, title)
CARDS = [('ask', ':violet[:material/forum:]', 'Ask the knowledge base'),
         ('meet', ':orange[:material/groups:]', 'Meetings and minutes'),
         ('docs', ':blue[:material/document_scanner:]', 'Scanned pages'),
         ('docs', ':green[:material/translate:]', 'Translate'),
         ('todo', ':red[:material/checklist:]', 'To-do list and calendar'),
         ('admin', ':gray[:material/manage_accounts:]', 'Account and admin')]
LANG_COLOUR = {'en': 'blue', 'fr': 'violet'}


def go(page):
    S.page = page


@st.cache_data
def latest_meetings():
    with open(os.path.join(DATA, 'meetings', 'meetings.json'), encoding='utf-8') as f:
        meetings = json.load(f)
    return sorted(meetings.items(), key=lambda m: m[1]['date'], reverse=True)


def card_notes(n_open):
    """The small count line under each card, in card order."""
    n_audio = sum(f['kind'] == 'audio' for f in S.files.values())
    n_scans = sum(d.startswith('scan_') for d in archive())
    return [f'{len(archive())} documents in the company archive', f'{len(latest_meetings())} transcripts · {n_audio} new recordings',
            f'{n_scans} pages in the archive', 'English · Arabic · French', f'{n_open} open items',
            f'{S.role.capitalize()} account']


def cards(n_open):
    notes = card_notes(n_open)
    for row in range(0, len(CARDS), 2):
        for n, (column, (page, icon, title)) in enumerate(zip(st.columns(2), CARDS[row:row + 2]), start=row):
            with column.container(border=True, key=f'card_{n}'):
                st.markdown(f'## {icon}')
                st.markdown(f'**{title}**')
                note, open_ = st.columns([3, 2], vertical_alignment='center')
                note.caption(notes[n])
                open_.button('Open', key=f'open_{n}', on_click=go, args=(page,), type='tertiary',
                             icon=':material/arrow_forward:')


def send_question():
    if S.get('quick_q'):
        S.pending, S.page = S.quick_q, 'ask'


def hero():
    """The dark violet banner with the quick question box."""
    with st.container(key='hero'):
        st.markdown("### Ask your company's memory")
        st.markdown('Meetings, policies and scans in English, Arabic and French, answered with citations.')
        with st.form('quick', border=False, clear_on_submit=True):
            box, button = st.columns([4, 1], vertical_alignment='bottom')
            box.text_input('Quick question', placeholder='Who owns the Atlas data pipeline?',
                           label_visibility='collapsed', key='quick_q')
            button.form_submit_button('Search', width='stretch', on_click=send_question)


def coming_up(upcoming):
    """The next three open items on the user's to-do list (dated ones first)."""
    if upcoming:
        st.caption('COMING UP')
    for i in upcoming[:3]:
        with st.container(border=True, key=f"feed_todo_{i['id']}"):
            icon = ':orange[:material/event:]' if i['kind'] == 'event' else ':violet[:material/task_alt:]'
            st.markdown(f"{icon} **{html.escape(i['title'])}**")
            st.caption(' · '.join(x for x in [i['due'] or 'no date', i['owner']] if x))


def meeting_card(mid, m):
    with st.container(border=True, key=f'feed_{mid}'):
        st.markdown(f"**{html.escape(m['title'])}**")
        st.caption(f"{m['date']} · {len(m['lines'])} turns")
        st.badge(m['language'].upper(), color=LANG_COLOUR.get(m['language'], 'orange'))
        if m['confidential']:
            st.badge('Confidential', icon=':material/lock:', color='red')


def feed(upcoming):
    title, refresh = st.columns([3, 2], vertical_alignment='center')
    title.markdown('### Activity')
    title.caption('Latest meetings and your work')
    refresh.button('Refresh', icon=':material/refresh:', type='tertiary', key='feed_refresh')
    with st.container(border=True, key='feed_session'):
        st.markdown('**This session**')
        st.caption(f"{len(S.out.get('ask', {}))} questions answered · {len(S.out.get('meeting', {}))} meetings processed · "
                   f"{len(S.out.get('scan', {}))} pages read · {len(S.files)} files in your library")
    coming_up(upcoming)
    st.caption('LATEST MEETINGS')
    see = accounts.can_see_confidential(S.role)
    for mid, m in [x for x in latest_meetings() if see or not x[1]['confidential']][:4]:
        meeting_card(mid, m)


def page():
    upcoming = sorted([i for i in planner.load_items(S.user) if not i['done']],
                      key=lambda i: (i['due'] or '9999', i['time']))
    main, side = st.columns([2.3, 1], gap='large')
    with main:
        st.markdown(f'### What do you want to work on today, {html.escape(S.user)}?')
        st.caption('Pick a task, or ask the knowledge base straight away below.')
        cards(len(upcoming))
        hero()
    with side:
        feed(upcoming)
