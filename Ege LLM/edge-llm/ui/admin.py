"""Admin page in Carla's layout (profile, password, system with the retrieval method, file library, audit log)
over Hadi's accounts, sessions and audit log."""
import os
import html
import pandas as pd
import streamlit as st
from src.common import LOGS, ollama_up
from src import accounts
from ui.library import S, remove_file
from ui import system
from ui.ask import archive


def audit_log():
    path = os.path.join(LOGS, 'audit.csv')
    if not os.path.exists(path):
        return pd.DataFrame(columns=['time', 'user', 'role', 'action', 'query', 'blocked', 'reason', 'chunks'])
    return pd.read_csv(path, dtype=str).fillna('')


def profile(log):
    see = accounts.can_see_confidential(S.role)
    st.markdown('**Profile**')
    avatar, who = st.columns([1, 5], vertical_alignment='center')
    avatar.markdown(f'## {html.escape(S.user[:1].upper())}')
    who.markdown(f'**{html.escape(S.user)}**')
    who.badge(S.role.capitalize(), icon=':material/badge:', color='blue')
    allowed = ['Ask questions with cited answers', 'Process meetings, scans and translations',
               'See confidential documents' if see else 'Confidential documents are hidden',
               'Read the audit log' if see else 'No access to the audit log']
    st.markdown('\n'.join(f'- {a}' for a in allowed))
    hours = accounts.session_hours_left(S.get('token'))
    st.caption(f'Your login ends in {hours:.1f} h' if hours else f'Session length: {accounts.SESSION_HOURS} h')
    mine = log[log.user == S.user]
    a, b, c = st.columns(3)
    a.metric('Questions this session', len(S.out.get('ask', {})))
    b.metric('Files in library', len(S.files))
    c.metric('Logged events', len(mine))
    if len(mine):
        st.dataframe(mine[['time', 'action', 'query', 'reason']].tail(5).iloc[::-1], hide_index=True)


def check_new_password(old, new, again):
    if accounts.authenticate(S.user, old) is None:
        return 'Current password is wrong.'
    if len(new) < 8:
        return 'Use at least 8 characters.'
    return 'The two new passwords differ.' if new != again else ''


def change_password():
    st.markdown('**Change password**')
    with st.form('password', clear_on_submit=True, border=False):
        old = st.text_input('Current password', type='password')
        new = st.text_input('New password', type='password')
        again = st.text_input('Repeat new password', type='password')
        if not st.form_submit_button('Update password', type='primary'):
            return
    problem = check_new_password(old, new, again)
    if problem:
        st.error(problem)
        return
    accounts.add_user(S.user, new, S.role)
    accounts.audit((S.user, S.role), 'password', '', {'reason': 'changed'})
    st.success('Password updated.')


METHODS = ['hybrid', 'dense', 'tfidf']


def system_status():
    with st.container(border=True):
        st.markdown('**System**')
        s1, s2 = st.columns(2)
        s1.markdown(f"Ollama: **{'running' if ollama_up() else 'not running'}**  \n"
                    f'Installed models: **{system.installed_models()}**  \n'
                    f'In memory now: **{system.loaded_model()}**  \n'
                    f"Network: **{'online' if system.online() else 'offline'}**")
        s2.markdown(f'Company documents: **{len(archive())}**  \nLanguages: **English, Arabic, French**  \n'
                    f'Session length: **{accounts.SESSION_HOURS} h**')
        S.method = st.selectbox('Retrieval method', METHODS, index=METHODS.index(S.method),
                                help='hybrid = keywords + meaning (best); dense = meaning only, works across '
                                     'languages; tfidf = exact keywords only (fastest).')


def file_library():
    with st.container(border=True):
        st.markdown(f'**File library ({len(S.files)})**')
        for name, f in list(S.files.items()):
            c1, c2, c3 = st.columns([6, 2, 2], vertical_alignment='center')
            c1.write(name)
            c2.caption(f"{f['kind']} · {os.path.getsize(f['path']) / 1024:,.0f} KB")
            if c3.button('Remove', key=f'rm_{name}', icon=':material/close:', type='tertiary'):
                remove_file(name)
                st.rerun()
        if not S.files:
            st.caption('Empty. Files you add in Ask, Meetings or Documents are saved here on this laptop.')


def page():
    log = audit_log()
    left, right = st.columns([3, 2], gap='medium')
    with left, st.container(border=True, height='stretch'):
        profile(log)
    with right, st.container(border=True, height='stretch'):
        change_password()
    system_status()
    file_library()
    with st.container(border=True):
        st.markdown('**Audit log**')
        if accounts.can_see_confidential(S.role):
            st.dataframe(log.tail(200).iloc[::-1], hide_index=True, width='stretch')
        else:
            st.info('Only managers can view the audit log.')
