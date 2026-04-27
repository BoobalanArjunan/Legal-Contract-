"""
Main Streamlit application for the RAG system.
Provides UI for document upload, querying, and evidence display.
"""

import os
import sys
from pathlib import Path
from typing import List, Dict, Any, Optional
import streamlit as st
from datetime import datetime

# Add project root to path
project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root))

from src.api.ragsystem import RAGSystem
from src.frontend.login import LoginManager, require_auth


# Initialize RAG system
@st.cache_resource
def get_rag_system():
    """Get or create RAG system instance."""
    return RAGSystem()


def show_upload_tab(rag_system: RAGSystem):
    """Display the document upload tab."""
    st.header("📄 Upload Contracts")
    
    # File uploader
    uploaded_files = st.file_uploader(
        "Select legal documents (PDF, TXT, MD)",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
        help="Upload legal contracts for analysis"
    )
    
    # Process button
    if uploaded_files:
        st.write(f"**{len(uploaded_files)} file(s) selected**")
        
        if st.button("Inject/Process Documents", type="primary"):
            with st.spinner("Processing documents..."):
                success_count = 0
                
                for uploaded_file in uploaded_files:
                    # Save to temp file
                    temp_path = Path(f"/tmp/{uploaded_file.name}")
                    temp_path.write_bytes(uploaded_file.getvalue())
                    
                    # Add to RAG system
                    if rag_system.add_document(str(temp_path)):
                        success_count += 1
                    
                    # Clean up
                    if temp_path.exists():
                        temp_path.unlink()
                
                if success_count > 0:
                    st.success(f"Successfully processed {success_count} document(s)")
                else:
                    st.error("Failed to process documents")
    
    # Show document count
    doc_count = rag_system.get_document_count()
    st.info(f"📊 Indexed documents: {doc_count}")


def show_query_tab(rag_system: RAGSystem):
    """Display the query tab."""
    st.header("💬 Ask Questions")
    
    # Query input
    query = st.text_area(
        "Enter your question about the contracts",
        placeholder="e.g., What are the payment terms in this agreement?",
        height=100
    )
    
    # Number of results
    n_results = st.slider("Number of results", 1, 10, 5)
    
    # Submit button
    if st.button("Submit Query", type="primary"):
        if not query.strip():
            st.error("Please enter a question")
            return
        
        with st.spinner("Searching and generating answer..."):
            # Query the RAG system
            answer, sources = rag_system.query(query, n_results)
            
            # Display answer
            st.markdown("### 📝 Answer")
            st.markdown(answer)
            
            # Display sources
            if sources:
                st.markdown("### 📚 Sources")
                
                for source in sources:
                    with st.expander(f"📄 {source['file']} (Relevance: {source['relevance']:.2f})"):
                        st.markdown(f"**Source Text:**")
                        st.markdown(source['text'])
                        
                        # View evidence button
                        if st.button(f"View Evidence", key=f"evidence_{source['id']}"):
                            st.info("Evidence highlighted from source document")
            else:
                st.warning("No sources found for this query")


def show_evidence_viewer(sources: List[Dict[str, Any]]):
    """Display the evidence viewer."""
    st.header("🔍 View Evidence")
    
    for source in sources:
        with st.container():
            st.markdown(f"**File:** {source['file']}")
            st.markdown(f"**Relevance Score:** {source['relevance']:.2f}")
            st.markdown("---")
            st.markdown(source['text'])
            st.markdown("---")


def show_sidebar():
    """Display the sidebar with user info and navigation."""
    # Get current user
    user = LoginManager.get_current_user()
    
    # Sidebar
    st.sidebar.title("⚖️ Legal Contract Intelligence")
    
    if user:
        st.sidebar.markdown(f"**Logged in as:** {user['username']}")
        st.sidebar.markdown(f"**Login time:** {user['login_time']}")
        
        if st.sidebar.button("Logout"):
            LoginManager.logout()
            st.rerun()
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("### Navigation")
    
    # Navigation
    page = st.sidebar.radio("Go to", ["Upload", "Ask Question", "View Evidence"])
    
    return page


def main():
    """Main application."""
    # Page config
    st.set_page_config(
        page_title="Legal Contract Intelligence",
        page_icon="⚖️",
        layout="wide"
    )
    
    # Check authentication
    from src.frontend.login import show_login_page
    LoginManager.init_session()
    if not LoginManager.is_authenticated():
        show_login_page()
        return

    # Get RAG system
    rag_system = get_rag_system()

    # Show sidebar and get current page
    page = show_sidebar()

    st.markdown("---")

    # Show content based on selected page
    if page == "Upload":
        show_upload_tab(rag_system)
    elif page == "Ask Question":
        show_query_tab(rag_system)
    elif page == "View Evidence":
        # Get last query sources from session state
        if "last_sources" in st.session_state:
            show_evidence_viewer(st.session_state["last_sources"])
        else:
            st.info("Ask a question first to view evidence")


if __name__ == "__main__":
    main()