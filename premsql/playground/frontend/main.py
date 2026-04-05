import streamlit as st
from premsql.playground.frontend.components.chat import ChatComponent 
from premsql.playground.frontend.components.session import SessionComponent
from premsql.playground.frontend.components.uploader import UploadComponent

st.set_page_config(page_title="NL2SQL", page_icon="🎅", layout="wide")

def render_main_view():
    session_component = SessionComponent()
    
    selected_session = session_component.render_list_sessions()
    session_creation = session_component.render_register_session()
    session_component.render_additional_links()

    if session_creation is not None:
        if session_creation.status_code == 200:
            new_session_name = session_creation.session_name 
            st.success(f"New session created: {new_session_name}")
            ChatComponent().render_chat_env(session_name=new_session_name)
    if selected_session is not None:
        ChatComponent().render_chat_env(session_name=selected_session)
    
    session_component.render_delete_session_view()

def main():
    _, col2, _ = st.sidebar.columns([1, 2, 1])
    with col2:
        st.image(
            r"C:\All Things\3- University of Allahabad\MCA\Semester VIII\premsql-main\premsql-main\premsql\playground\frontend\generatedimage.png",
            use_container_width=True,
            width=100,
            clamp=True,
        )
        st.header("NL2SQL")
    st.title("NL2SQL")
    
    # Add navigation
    selected_page = st.sidebar.selectbox("Navigation", ["Chat", "Upload CSVs or use Kaggle"])
    
    if selected_page == "Chat":
        st.write("Welcome to the NL2SQL. Select or create a session to get started.")
        render_main_view()
    else:
        st.write(
            "You can either upload multiple CSV files or enter a valid Kaggle dataset ID. "
            "This will convert all CSVs into a SQLite Database you can then "
            "query using natural language with NL2SQL."
        )
        UploadComponent.render_kaggle_view()
        UploadComponent.render_csv_upload_view()

if __name__ == "__main__":
    main()