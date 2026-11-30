"""Calendar page: open, dated to-do items on a month grid, and an .ics export (ported from Carla's version)."""
import calendar
from datetime import date, timedelta
import streamlit as st
from src import planner
from ui.library import S

DAYS = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']


def month_picker(prefix):
    """Previous / next month buttons; returns the first day of the month on screen."""
    key = f'{prefix}month'
    S.setdefault(key, date.today().replace(day=1))
    back, label, ahead = st.columns([1, 4, 1], vertical_alignment='center')
    if back.button('', icon=':material/chevron_left:', key=f'{prefix}back', type='tertiary', help='Previous month'):
        S[key] = (S[key] - timedelta(days=1)).replace(day=1)
    if ahead.button('', icon=':material/chevron_right:', key=f'{prefix}next', type='tertiary', help='Next month'):
        S[key] = (S[key] + timedelta(days=32)).replace(day=1)
    label.markdown(f"**{S[key].strftime('%B %Y')}**", text_alignment='center')
    return S[key]


def by_day(items):
    """Date -> open items due that day."""
    days = {}
    for i in items:
        if i['due'] and not i['done']:
            days.setdefault(i['due'], []).append(i)
    return days


def day_cell(col, number, there, compact):
    """One day of the grid: dots when compact, else up to three titles."""
    if compact:
        dots = (':violet[●]' if any(i['kind'] == 'task' for i in there) else '') + \
               (':orange[●]' if any(i['kind'] == 'event' for i in there) else '')
        col.markdown(f'{number}  \n{dots}' if dots else number)
        return
    box = col.container(border=True, height=118, gap='xxsmall')
    box.markdown(number)
    for i in there[:3]:
        box.badge(i['title'][:16], color='orange' if i['kind'] == 'event' else 'violet')
    if len(there) > 3:
        box.caption(f'+{len(there) - 3} more')


def month_view(items, prefix, compact=False):
    """A month calendar with the open, dated items on their days."""
    month, days, today = month_picker(prefix), by_day(items), date.today().isoformat()
    for col, name in zip(st.columns(7), DAYS):
        col.caption(name[:1] if compact else name)
    for week in calendar.monthcalendar(month.year, month.month):
        for col, n in zip(st.columns(7, gap='small'), week):
            if not n:
                continue
            d = month.replace(day=n).isoformat()
            day_cell(col, f':violet-background[**{n}**]' if d == today else f'**{n}**', days.get(d, []), compact)


def page():
    """The Calendar section."""
    items = planner.load_items(S.user)
    st.caption('Your tasks (violet) and events (orange) on their days. Ticked-off items leave the calendar.')
    with st.container(border=True):
        month_view(items, 'cal_')
    month = S['cal_month'].strftime('%Y-%m')
    this_month = sorted([i for i in items if i['due'].startswith(month) and not i['done']],
                        key=lambda i: (i['due'], i['time']))
    st.markdown(f'**This month** · {len(this_month)} item(s)')
    for i in this_month:
        day = date.fromisoformat(i['due']).strftime('%a %d %b')
        icon = ':orange[:material/event:]' if i['kind'] == 'event' else ':violet[:material/task_alt:]'
        st.markdown(f"{icon} **{day}** {i['time']} · {i['title']}"
                    + (f" · _{i['owner']}_" if i['owner'] else ''))
    st.download_button('Download for Outlook, Google or Apple Calendar (.ics)', planner.to_ics(items),
                       'my_calendar.ics', 'text/calendar', icon=':material/calendar_add_on:')
