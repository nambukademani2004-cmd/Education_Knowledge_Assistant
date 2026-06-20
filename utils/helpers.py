import os
import streamlit as st

# Define target paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data", "textbooks")
VECTORSTORE_DIR = os.path.join(BASE_DIR, "vectorstore")
CACHE_DIR = os.path.join(VECTORSTORE_DIR, "cache")

# Classes and Subjects
SUPPORTED_CLASSES = ["Class 8", "Class 9", "Class 10", "Class 11", "Class 12"]
SUPPORTED_SUBJECTS = [
    "Mathematics", "Physics", "Chemistry", "Biology", "Science",
    "Social Science", "History", "Geography", "Political Science",
    "Economics", "English", "Computer Science"
]

def initialize_directories():
    """Ensure all required project directories exist."""
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(VECTORSTORE_DIR, exist_ok=True)
    os.makedirs(CACHE_DIR, exist_ok=True)

# CSS for Premium SaaS styling
GLASSMORPHISM_CSS = """
<style>
/* Animated background */
@keyframes gradient-bg {
    0% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}

.stApp {
    background: linear-gradient(-45deg, #0F172A, #1E1B4B, #312E81, #0F172A);
    background-size: 400% 400%;
    animation: gradient-bg 15s ease infinite;
    color: #F8FAFC !important;
}

/* Sidebar styling */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #1E1B4B 0%, #0F172A 100%) !important;
    border-right: 1px solid rgba(59, 130, 246, 0.2) !important;
}

/* Glassmorphism cards */
.glass-card {
    background: rgba(30, 27, 75, 0.45);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border-radius: 16px;
    border: 1px solid rgba(255, 255, 255, 0.1);
    box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
    padding: 24px;
    margin-bottom: 20px;
    transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
}

.glass-card:hover {
    transform: translateY(-5px);
    border-color: rgba(6, 182, 212, 0.4);
    box-shadow: 0 12px 40px 0 rgba(6, 182, 212, 0.2);
}

/* Glowing border cards */
.glow-card-cyan {
    background: rgba(15, 23, 42, 0.6);
    backdrop-filter: blur(8px);
    border-radius: 12px;
    border: 1px solid rgba(6, 182, 212, 0.3);
    box-shadow: 0 0 15px rgba(6, 182, 212, 0.1);
    padding: 20px;
    margin: 10px 0px;
    transition: 0.3s;
}

.glow-card-cyan:hover {
    box-shadow: 0 0 25px rgba(6, 182, 212, 0.35);
    border-color: rgba(6, 182, 212, 0.6);
}

.glow-card-blue {
    background: rgba(15, 23, 42, 0.6);
    backdrop-filter: blur(8px);
    border-radius: 12px;
    border: 1px solid rgba(59, 130, 246, 0.3);
    box-shadow: 0 0 15px rgba(59, 130, 246, 0.1);
    padding: 20px;
    margin: 10px 0px;
    transition: 0.3s;
}

.glow-card-blue:hover {
    box-shadow: 0 0 25px rgba(59, 130, 246, 0.35);
    border-color: rgba(59, 130, 246, 0.6);
}

/* Statistics card container */
.stats-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
    gap: 16px;
    margin-bottom: 25px;
}

.stat-item {
    background: rgba(255, 255, 255, 0.03);
    backdrop-filter: blur(10px);
    border-radius: 12px;
    border: 1px solid rgba(255, 255, 255, 0.05);
    padding: 16px;
    text-align: center;
    transition: 0.3s;
}

.stat-item:hover {
    background: rgba(255, 255, 255, 0.06);
    border-color: rgba(168, 85, 247, 0.4);
    transform: scale(1.05);
}

.stat-val {
    font-size: 2rem;
    font-weight: 700;
    background: linear-gradient(45deg, #A855F7, #3B82F6, #06B6D4);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 4px;
}

.stat-lbl {
    font-size: 0.85rem;
    color: #94A3B8;
}

/* Gradient Buttons styling override */
div.stButton > button {
    background: linear-gradient(135deg, #4F46E5 0%, #06B6D4 100%) !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    padding: 10px 24px !important;
    font-weight: 600 !important;
    box-shadow: 0 4px 15px rgba(6, 182, 212, 0.2) !important;
    transition: all 0.3s ease !important;
    width: 100%;
}

div.stButton > button:hover {
    transform: translateY(-2px) scale(1.02) !important;
    box-shadow: 0 6px 20px rgba(6, 182, 212, 0.4) !important;
    background: linear-gradient(135deg, #6366F1 0%, #0891B2 100%) !important;
}

/* Chat bubles */
.chat-container {
    display: flex;
    flex-direction: column;
    gap: 12px;
    margin-bottom: 20px;
}

.chat-bubble {
    padding: 14px 18px;
    border-radius: 16px;
    max-width: 85%;
    line-height: 1.5;
}

.chat-user {
    align-self: flex-end;
    background: rgba(59, 130, 246, 0.15);
    border: 1px solid rgba(59, 130, 246, 0.3);
    border-bottom-right-radius: 4px;
}

.chat-assistant {
    align-self: flex-start;
    background: rgba(30, 27, 75, 0.45);
    border: 1px solid rgba(168, 85, 247, 0.3);
    border-bottom-left-radius: 4px;
}

/* Glowing citation headers */
.citation-header {
    font-size: 0.9rem;
    font-weight: 600;
    color: #06B6D4;
    margin-bottom: 8px;
    display: flex;
    align-items: center;
    gap: 6px;
}

/* Floating particles container styling */
.particles-container {
    position: fixed;
    top: 0;
    left: 0;
    width: 100%;
    height: 100%;
    z-index: -1;
    overflow: hidden;
    pointer-events: none;
}
</style>
"""

FLOATING_PARTICLES_HTML = """
<div class="particles-container">
  <svg width="100%" height="100%" xmlns="http://www.w3.org/2000/svg">
    <circle cx="10%" cy="20%" r="2" fill="#06B6D4" opacity="0.3">
      <animate attributeName="cy" values="20%;80%;20%" dur="20s" repeatCount="indefinite" />
      <animate attributeName="cx" values="10%;30%;10%" dur="15s" repeatCount="indefinite" />
    </circle>
    <circle cx="85%" cy="15%" r="3" fill="#3B82F6" opacity="0.25">
      <animate attributeName="cy" values="15%;85%;15%" dur="25s" repeatCount="indefinite" />
      <animate attributeName="cx" values="85%;70%;85%" dur="18s" repeatCount="indefinite" />
    </circle>
    <circle cx="50%" cy="75%" r="1.5" fill="#A855F7" opacity="0.35">
      <animate attributeName="cy" values="75%;25%;75%" dur="18s" repeatCount="indefinite" />
      <animate attributeName="cx" values="50%;60%;50%" dur="22s" repeatCount="indefinite" />
    </circle>
    <circle cx="30%" cy="60%" r="2.5" fill="#06B6D4" opacity="0.2">
      <animate attributeName="cy" values="60%;10%;60%" dur="30s" repeatCount="indefinite" />
      <animate attributeName="cx" values="30%;15%;30%" dur="20s" repeatCount="indefinite" />
    </circle>
  </svg>
</div>
"""
