import streamlit as st
from typing import Tuple, Optional
from pathlib import Path
from premsql.playground.frontend.utils import (
    download_from_kaggle,
    migrate_from_csv_to_sqlite,
    _is_valid_kaggle_id,
    migrate_local_csvs_to_sqlite
)
from premsql.playground.backend.backend_client import BackendAPIClient
from premsql.playground.inference_server.api_client import InferenceServerAPIClient
from premsql.playground.backend.api.pydantic_models import SessionCreationRequest
from premsql.logger import setup_console_logger

logger = setup_console_logger("[UPLOAD-COMPONENT]")

AGENT_SERVER_URL = "http://localhost:8100"


def _auto_register_session(session_name: str, db_path: str) -> bool:
    """
    Automatically create an agent session for uploaded data and register it.
    1. Tell the agent server to create a new session for this DB
    2. Register the session in Django backend
    Returns True on success.
    """
    inference_client = InferenceServerAPIClient()
    backend_client = BackendAPIClient()

    # Step 1: Check if agent server is online
    status = inference_client.is_online(base_url=AGENT_SERVER_URL)
    if status != 200:
        st.error(
            "⚠️ Agent Server is not running! "
            "Please start the agent server first (launch_playground.bat)"
        )
        return False

    # Step 2: Create a dynamic session on the agent server
    try:
        result = inference_client.create_session(
            base_url=AGENT_SERVER_URL,
            session_name=session_name,
            db_path=str(db_path),
        )
        if result.get("status") != 200:
            st.error(f"Failed to create agent session: {result.get('detail', 'Unknown error')}")
            return False
        logger.info(f"Agent session created: {session_name}")
    except Exception as e:
        st.error(f"Failed to connect to Agent Server: {str(e)}")
        return False

    # Step 3: Register the session in Django backend (fetches info from agent server)
    try:
        response = backend_client.create_session(
            request=SessionCreationRequest(
                base_url=AGENT_SERVER_URL,
                session_name=session_name,
            )
        )
        if response.status_code == 200:
            logger.info(f"Session registered in backend: {session_name}")
            return True
        else:
            st.error(f"Failed to register session: {response.error_message}")
            return False
    except Exception as e:
        st.error(f"Failed to register session in backend: {str(e)}")
        return False


class UploadComponent:
    @staticmethod
    def render_kaggle_view() -> Tuple[Optional[str], Optional[Path]]:
        session_name = None
        sqlite_db_path = None

        with st.sidebar:
            with st.expander(label="Upload From Kaggle"):
                with st.form(key="kaggle", clear_on_submit=True):
                    session_name = st.text_input(label="Enter session name")
                    kaggle_id = st.text_input(label="Enter kaggle id")
                    submit = st.form_submit_button(label="Submit")

                    if submit:
                        if not session_name:
                            st.error("Please enter a session name")
                            return None, None

                        if not _is_valid_kaggle_id(kaggle_id):
                            st.error("Invalid Kaggle Id")
                            return None, None

                        try:
                            with st.spinner(text="Downloading from Kaggle"):
                                path = download_from_kaggle(kaggle_dataset_id=kaggle_id)

                            with st.spinner(text="Converting to SQLite"):
                                sqlite_db_path = migrate_from_csv_to_sqlite(
                                    folder_containing_csvs=path,
                                    session_name=session_name
                                )

                            with st.spinner(text="Creating agent session..."):
                                success = _auto_register_session(
                                    session_name=session_name,
                                    db_path=str(sqlite_db_path),
                                )

                            if success:
                                st.success(
                                    f"✅ Session '{session_name}' created! "
                                    f"Switch to the Chat tab and select it from the sidebar."
                                )
                            else:
                                st.warning(
                                    "Files downloaded but session creation failed. "
                                    "Check that the agent server is running."
                                )
                        except Exception as e:
                            st.error(f"Error processing files: {str(e)}")

    @staticmethod
    def render_csv_upload_view() -> Tuple[Optional[str], Optional[Path]]:
        with st.sidebar:
            with st.expander(label="Upload CSV Files"):
                with st.form(key="csv_upload", clear_on_submit=True):
                    session_name = st.text_input(label="Enter session name")
                    uploaded_files = st.file_uploader(
                        label="Upload CSV files",
                        type="csv",
                        accept_multiple_files=True
                    )
                    submit = st.form_submit_button(label="Submit")

                    if submit:
                        if not session_name:
                            st.error("Please enter a session name")
                            return None, None

                        if not uploaded_files:
                            st.error("Please upload at least one CSV file")
                            return None, None

                        try:
                            with st.spinner(text="Converting CSVs to SQLite..."):
                                sqlite_db_path = migrate_local_csvs_to_sqlite(
                                    uploaded_files=uploaded_files,
                                    session_name=session_name
                                )

                            with st.spinner(text="Creating agent session..."):
                                success = _auto_register_session(
                                    session_name=session_name,
                                    db_path=str(sqlite_db_path),
                                )

                            if success:
                                st.success(
                                    f"✅ Session '{session_name}' created! "
                                    f"Switch to the Chat tab and select it from the sidebar."
                                )
                            else:
                                st.warning(
                                    "Files uploaded but session creation failed. "
                                    "Check that the agent server is running."
                                )
                        except Exception as e:
                            st.error(f"Error processing files: {str(e)}")
