"""Streamlit app: login, the left navigation pane, and the section on screen (each section lives in ui/).
Look: Carla's dashboard design (violet theme in .streamlit/config.toml, the CSS below, sidebar navigation)."""
import html
import streamlit as st
from src import accounts
from src.common import ollama_up
from ui import library
from ui import ask, meetings, home, admin, system, todo, agenda, documents

st.set_page_config(page_title='Meeting Intelligence', layout='wide', initial_sidebar_state='expanded')
S = st.session_state
# key -> (menu name, Material icon, heading colour, caption under the heading)
PAGES = {'home': ('Home', 'home', 'violet', ''),
         'ask': ('Ask', 'forum', 'violet', ''),
         'meet': ('Meetings', 'groups', 'orange', 'Turn recordings or transcripts into minutes, action items and dates. '
                  'They go straight onto your to-do list and calendar on the right.'),
         'todo': ('To-do list', 'checklist', 'violet', ''),
         'cal': ('Calendar', 'calendar_month', 'blue', ''),
         'docs': ('Documents', 'description', 'blue', 'Read scanned pages, translate text and browse the archive by topic.'),
         'admin': ('Account and admin', 'shield_person', 'gray', '')}
NAV = {'admin': 'Admin'}
STYLE = '''<style>
header[data-testid="stHeader"] {background: transparent;}
#MainMenu, footer, .stDeployButton, [data-testid="stToolbar"] {display: none !important;}
[data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li, textarea, input {unicode-bidi: plaintext; text-align: start;}
[class*="st-key-nav_"] button {justify-content: flex-start; padding-left: 14px;}
[class*="st-key-nav_"] button > div {justify-content: flex-start; width: 100%;}
.st-key-hero {background: linear-gradient(120deg, #2A2540 0%, #3B2F6B 60%, #5B47B8 100%); border-radius: 18px; padding: 26px 28px;}
.st-key-hero h3, .st-key-hero p, .st-key-hero label {color: #FFFFFF !important;}
.st-key-hero button {background: #C6F36B !important; color: #1F1B2E !important; border: none !important; font-weight: 700;}
[class*="st-key-card_"] {background: #FFFFFF; border-radius: 16px; transition: box-shadow .15s;}
[class*="st-key-card_"]:hover {box-shadow: 0 6px 18px rgba(91, 71, 184, .14);}
[class*="st-key-feed_"] {background: #FFFFFF; border-radius: 14px;}
</style>'''
st.html(STYLE)


def restore_login():
    found = accounts.session_user(st.query_params.get('s'))
    if 'role' not in S and found:
        S.user, S.role = found
        S.token = st.query_params.get('s')


def login_form():
    with st.columns([1, 1.2, 1])[1]:
        st.subheader(':violet[Meeting] Intelligence')
        st.caption('Runs on this laptop. Nothing leaves the building.')
        form = st.form('login')
    user, password = form.text_input('Username'), form.text_input('Password', type='password')
    if not form.form_submit_button('Log in', type='primary', width='stretch'):
        return
    role = accounts.authenticate(user, password)
    accounts.audit((user, role or '-'), 'login', '', {'blocked': role is None, 'reason': '' if role else 'bad password'})
    if not role:
        form.error('Wrong username or password')
        return
    S.user, S.role, S.token = user, role, accounts.new_session(user, role)
    st.query_params['s'] = S.token
    st.rerun()


def go(page):
    S.page = page


def profile_chip():
    with st.sidebar.container(border=True):
        avatar, who = st.columns([1, 3], vertical_alignment='center')
        avatar.markdown(f'### :violet[{html.escape(S.user[:1].upper())}]')
        who.markdown(f'**{html.escape(S.user)}**')
        who.caption(f'{S.role.capitalize()} account')


def navigation():
    if S.get('page') not in PAGES:
        wanted = st.query_params.get('page')
        S.page = wanted if wanted in PAGES else 'home'
    st.sidebar.caption('WORKSPACE')
    for key, (name, icon, _, _) in PAGES.items():
        st.sidebar.button(NAV.get(key, name), icon=f':material/{icon}:', key=f'nav_{key}', width='stretch',
                          type='primary' if S.page == key else 'tertiary', on_click=go, args=(key,))
    st.query_params['page'] = S.page
    return S.page


def status():
    see = accounts.can_see_confidential(S.role)
    st.sidebar.divider()
    st.sidebar.caption('STATUS')
    st.sidebar.caption(f"Network: **{'online' if system.online() else 'offline'}**  \n"
                       f'Model: **{system.loaded_model()}**  \n'
                       f"Ollama: **{'running' if ollama_up() else 'not running'}**  \n"
                       f'Indexed documents: **{len(ask.archive())}**  \n'
                       f'Retrieval: **{S.method}**  \n'
                       f"Confidential: **{'visible' if see else 'hidden'}**")
    if st.sidebar.button('Log out', icon=':material/logout:', type='tertiary'):
        accounts.end_session(S.get('token'))
        st.query_params.clear()
        S.clear()
        st.rerun()


def heading(page):
    name, icon, colour, note = PAGES[page]
    if page in ('home', 'ask'):
        return
    st.markdown(f'## :{colour}[:material/{icon}:] {name}')
    if note:
        st.caption(note)


restore_login()
if 'role' not in S:
    login_form()
    st.stop()

library.start()
S.setdefault('uploads', 0)
S.setdefault('method', 'hybrid')
st.sidebar.markdown('### :violet[Meeting] Intelligence')
profile_chip()
page = navigation()
status()
heading(page)
SECTIONS = {'home': home.page, 'ask': lambda: ask.page(S.method), 'meet': meetings.page, 'todo': todo.page,
            'cal': agenda.page, 'docs': documents.page, 'admin': admin.page}
SECTIONS[page]()
