import streamlit as st
from premsql.playground.backend.backend_client import BackendAPIClient
from premsql.playground.backend.api.pydantic_models import SessionCreationRequest

additional_link_markdown = """
**NL2SQL** — Natural Language to SQL, powered by local LLMs via Ollama.
"""

class SessionComponent:
    def __init__(self) -> None:
        self.backend_client = BackendAPIClient()
    
    def render_list_sessions(self):
        with st.sidebar:
            st.sidebar.title("Past Sessions")
            all_sessions = self.backend_client.list_sessions(page_size=100).sessions
            if all_sessions:
                all_sessions = [session.session_name for session in all_sessions]

                selected_session = st.selectbox(
                    label="Your Sessions",
                    options=all_sessions,
                )
                return selected_session
    
    def render_register_session(self):
        with st.sidebar:
            st.sidebar.title("Register new Session")
            with st.form(
                key="session_creation",
                clear_on_submit=True,
                border=100,
                enter_to_submit=False,
            ):

                base_url = st.text_input(
                    label="Agent Server URL",
                    placeholder="e.g. http://localhost:8100"
                )
                button = st.form_submit_button(label="Connect")
            if button:
                response = self.backend_client.create_session(
                    request=SessionCreationRequest(base_url=base_url)
                )
                if response.status_code == 500:
                    st.toast(body=st.markdown(response.error_message), icon="❌")
                else:
                    st.toast(body=f"Session: {response.session_name} created successfully", icon="🥳")
                return response
    
    def render_additional_links(self):
        with st.sidebar:
            with st.container(height=150):
                st.markdown(additional_link_markdown)

    
    def render_delete_session_view(self):
        with st.sidebar:
            with st.expander(label="Delete a session"):
                with st.form(key="delete_session", clear_on_submit=True, enter_to_submit=False):
                    session_name = st.text_input(label="Enter session name")
                    button = st.form_submit_button(label="Submit")
                    if button:
                        all_sessions = self.backend_client.list_sessions(page_size=100).sessions
                        all_sessions = [session.session_name for session in all_sessions]
                        if session_name not in all_sessions:
                            st.error("Session does not exist")
                        else:
                            self.backend_client.delete_session(session_name=session_name)
                            st.success(f"Deleted session: {session_name}. Please refresh")