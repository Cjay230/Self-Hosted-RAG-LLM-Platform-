"""To-do list page: tasks and dates found in meetings, plus items added by hand (ported from Carla's version)."""
import os
import tempfile
from datetime import date, timedelta
import pandas as pd
import streamlit as st
from src import planner
from ui.library import S

ICON = {'task': ':violet[:material/task_alt:]', 'event': ':orange[:material/event:]'}


def windows():
    """Time windows the list is grouped into, as tests on an item's due date."""
    today = date.today().isoformat()
    soon = (date.today() + timedelta(days=7)).isoformat()
    return {'Overdue': lambda d: d and d < today, 'Today': lambda d: d == today,
            'Next 7 days': lambda d: d and today < d <= soon, 'Later': lambda d: d and d > soon,
            'No date': lambda d: not d}


def save_done(items, item_id, key):
    """A tick box changed: store the new state."""
    for i in items:
        if i['id'] == item_id:
            i['done'] = S[key]
    planner.save_items(S.user, items)


def remove(items, item_id):
    """Delete one item from the list."""
    planner.save_items(S.user, [i for i in items if i['id'] != item_id])


def row(items, i, prefix, compact):
    """One line of the list: tick box, title, who and when, remove button."""
    tick, text, bin_ = st.columns([0.6, 6, 0.9], vertical_alignment='center')
    key = f"{prefix}done_{i['id']}"
    tick.checkbox('Done', value=i['done'], key=key, on_change=save_done, args=(items, i['id'], key),
                  label_visibility='collapsed')
    title = f"~~{i['title']}~~" if i['done'] else f"**{i['title']}**"
    text.markdown(f"{ICON[i['kind']]} {title}")
    when = (i['due'] + ' ' + i['time']).strip()
    text.caption(' · '.join(x for x in [i['owner'], when, '' if compact else i['source']] if x))
    if not compact:
        bin_.button('', key=f"{prefix}del_{i['id']}", icon=':material/close:', type='tertiary', on_click=remove,
                     args=(items, i['id']), help='Remove')


def filters(items, prefix):
    """Who to show and whether done items stay visible."""
    who, done_too = st.columns([3, 2], vertical_alignment='bottom')
    owners = who.multiselect('Assigned to', sorted({i['owner'] for i in items if i['owner']}),
                             placeholder='Everyone', key=f'{prefix}owners')
    show_done = done_too.toggle('Show done', key=f'{prefix}show_done')
    return [i for i in items if (show_done or not i['done']) and (not owners or i['owner'] in owners)]


def todo_view(items, prefix, compact=False):
    """The list grouped by when things are due; compact (for the Meetings side panel) shows 4 per group."""
    shown = [i for i in items if not i['done']] if compact else filters(items, prefix)
    for group, test in windows().items():
        rows = sorted([i for i in shown if test(i['due'])], key=lambda i: (i['due'], i['time']))
        if compact:
            rows = rows[:4]
        if rows:
            st.caption(group.upper())
        for i in rows:
            row(items, i, prefix, compact)
    if not shown:
        st.caption('Nothing to do yet. Analyse a meeting and its tasks and dates appear here.')


def counts(items):
    """Open, due soon, overdue and done, as four metrics."""
    today, soon = date.today().isoformat(), (date.today() + timedelta(days=7)).isoformat()
    open_items = [i for i in items if not i['done']]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric('Open', len(open_items), border=True)
    m2.metric('Due in 7 days', sum(today <= i['due'] <= soon for i in open_items if i['due']), border=True)
    m3.metric('Overdue', sum(i['due'] < today for i in open_items if i['due']), border=True)
    m4.metric('Done', len(items) - len(open_items), border=True)


def add_form(items):
    """Add a task or event by hand."""
    with st.expander('Add an item', icon=':material/add:'):
        with st.form('new_item', clear_on_submit=True, border=False):
            title = st.text_input('What')
            a, b, c = st.columns(3)
            owner, due, at = a.text_input('Who'), b.date_input('When', value=None), c.text_input('Time (HH:MM)')
            kind = st.segmented_control('Type', ['task', 'event'], default='task') or 'task'
            if st.form_submit_button('Add', type='primary') and title.strip():
                details = {'owner': owner.strip(), 'due': due.isoformat() if due else '', 'time': planner.valid_time(at)}
                planner.save_items(S.user, items + [planner.item(kind, title.strip(), details)])
                st.rerun()


def excel_download(items):
    """The whole list as an Excel file."""
    if not items:
        return
    rows = pd.DataFrame(items)[['title', 'kind', 'owner', 'due', 'time', 'source', 'done']]
    path = os.path.join(tempfile.mkdtemp(), 'my_todo.xlsx')
    rows.to_excel(path, index=False)
    with open(path, 'rb') as f:
        st.download_button('Export to Excel', f.read(), 'my_todo.xlsx', icon=':material/table_view:')


def page():
    """The To-do list section."""
    items = planner.load_items(S.user)
    st.caption('Tasks and dates found in your meetings, plus anything you add yourself. Tick things off as you go.')
    counts(items)
    with st.container(border=True):
        todo_view(items, 'todo_')
    add_form(items)
    excel_download(items)
