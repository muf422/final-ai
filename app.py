# app.py - Streamlit app with verse lookup, improved matching, per-word playback
import streamlit as st
import tempfile, os, math, html
from asr import transcribe_file
from utils import word_diff_score, audio_file_to_data_uri, clean_text_ar, analyze_mistakes_and_provide_feedback
from quran_api import fetch_ayah, fetch_surahs, fetch_ayah_audio
import librosa, soundfile as sf, base64
import numpy as np

# Try to import sounddevice for audio recording
try:
    import sounddevice as sd
    import threading
    import queue
    import time
    SOUNDDEVICE_AVAILABLE = True
except (OSError, ImportError) as e:
    sd = None
    threading = None
    queue = None
    time = None
    SOUNDDEVICE_AVAILABLE = False

st.set_page_config(page_title='Quran Recitation Feedback', layout='wide', initial_sidebar_state='collapsed')

# Apply custom theme colors - White and Green only
st.markdown("""
    <style>
    /* Override Streamlit's default dark theme */
    .stApp {
        background-color: #ffffff !important;
    }
    
    .main {
        background-color: #ffffff !important;
    }
    
    header {
        background-color: #ffffff !important;
    }
    
    footer {
        visibility: hidden;
    }
    
    body {
        background-color: #ffffff !important;
        color: #1d4f31 !important;
    }
    
    /* Main container */
    .block-container {
        background-color: #ffffff !important;
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    
    /* Override any dark backgrounds */
    div[data-testid="stAppViewContainer"] {
        background-color: #ffffff !important;
    }
    
    section[data-testid="stSidebar"] {
        background-color: #ffffff !important;
    }
    
    /* Text colors */
    h1, h2, h3, h4, h5, h6 {
        color: #1d4f31 !important;
    }
    
    p, span, div, label {
        color: #1d4f31 !important;
    }
    
    /* Buttons */
    .stButton > button {
        background-color: #1d4f31 !important;
        color: #ffffff !important;
        border: none !important;
        font-weight: bold !important;
        border-radius: 5px !important;
    }
    
    .stButton > button:hover {
        background-color: #2a6b41 !important;
        color: #ffffff !important;
    }
    
    /* Input fields */
    .stSelectbox > div > div {
        background-color: #ffffff !important;
    }
    
    .stNumberInput > div > div > input {
        background-color: #ffffff !important;
        color: #1d4f31 !important;
    }
    
    .stTextInput > div > div > input {
        background-color: #ffffff !important;
        color: #1d4f31 !important;
    }
    
    .stTextArea > div > div > textarea {
        background-color: #ffffff !important;
        color: #1d4f31 !important;
        border: 1px solid #1d4f31 !important;
    }
    
    /* Alerts and info boxes */
    .stSuccess {
        background-color: #e8f5e9 !important;
        color: #1d4f31 !important;
        border-left: 4px solid #1d4f31 !important;
    }
    
    .stInfo {
        background-color: #e8f5e9 !important;
        color: #1d4f31 !important;
        border-left: 4px solid #2a6b41 !important;
    }
    
    .stWarning {
        background-color: #f1f8e9 !important;
        color: #1d4f31 !important;
        border-left: 4px solid #4caf50 !important;
    }
    
    .stError {
        background-color: #e8f5e9 !important;
        color: #1d4f31 !important;
        border-left: 4px solid #1d4f31 !important;
    }
    
    /* Progress bars */
    .stProgress > div > div > div {
        background-color: #1d4f31 !important;
    }
    
    .stProgress > div > div {
        background-color: #e8f5e9 !important;
    }
    
    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        background-color: #ffffff !important;
    }
    
    .stTabs [data-baseweb="tab"] {
        color: #1d4f31 !important;
    }
    
    /* Divider */
    hr {
        border-color: #1d4f31 !important;
    }
    
    /* Caption */
    .stCaption {
        color: #1d4f31 !important;
    }
    
    /* Override any remaining dark elements */
    [data-testid="stMarkdownContainer"] {
        background-color: transparent !important;
    }
    
    /* Ensure all containers are white */
    div[class*="element-container"] {
        background-color: transparent !important;
    }
    </style>
""", unsafe_allow_html=True)

# Fetch surahs and create display names with caching
@st.cache_data
def get_surah_list():
    return fetch_surahs()

st.title('🕌 Quran Recitation Feedback')
st.write('_Master your Quranic recitation with AI-powered feedback_')

# Add progress indicator
progress_steps = ["📖 Select Verse", "🎧 Listen", "🎤 Record", "📊 Review"]
current_step = 0

if st.session_state.get('fetched_verse'):
    current_step = 1
if st.session_state.get('audio_data'):
    current_step = 2

st.divider()

# Create tabs for better organization
tab1, tab2, tab3 = st.tabs(["📖 Select & Listen", "🎤 Record", "📊 Results"])

with tab1:
    col_select, col_audio = st.columns([1, 1])
    
    with col_select:
        st.subheader("📍 Choose Your Verse")
        st.caption("Select Surah and Ayah to begin")

        st.markdown("**Select Surah:**")
        surahs = get_surah_list()
        if surahs:
            # Create dropdown with Surah names
            surah_options = [f"{s[0]}. {s[1]} ({s[2]} Ayahs)" for s in surahs]
            selected_surah = st.selectbox('', surah_options, key='surah_select', label_visibility='collapsed')
            selected_surah_num = int(selected_surah.split('.')[0])
            selected_surah_ayah_count = [s[2] for s in surahs if s[0] == selected_surah_num][0]
            
            # Ayah dropdown based on selected surah
            st.markdown("**Select Ayah:**")
            ayah_options = list(range(1, selected_surah_ayah_count + 1))
            ayah = st.selectbox('', ayah_options, key='ayah_select', label_visibility='collapsed')
            surah = selected_surah_num
            
            # Automatically fetch verse and audio when selection changes
            try:
                verse_text = fetch_ayah(surah, ayah)
                st.session_state['fetched_verse'] = verse_text
                st.session_state['selected_surah'] = surah
                st.session_state['selected_ayah'] = ayah
                
                # Also fetch reference audio
                audio_url = fetch_ayah_audio(surah, ayah)
                if audio_url:
                    st.session_state['reference_audio'] = audio_url
            except Exception as e:
                st.error('Failed to fetch verse: ' + str(e))
                st.session_state['fetched_verse'] = ''
                st.session_state['reference_audio'] = None
        else:
            st.error("Could not fetch Surahs list. Please try again later.")
            surah = st.number_input('Surah (1-114)', min_value=1, max_value=114, value=1, step=1)
            ayah = st.number_input('Ayah', min_value=1, value=1, step=1)

    with col_audio:
        st.subheader("🎧 Reference Audio")
        if st.session_state.get('reference_audio'):
            st.success("✅ Audio Ready!")
            st.audio(st.session_state['reference_audio'], format='audio/mp3')
            st.caption("Listen to the Alafasy recitation")
        else:
            st.info("👆 Select a verse to load reference audio")
    
    # Display the Quran verse text
    if st.session_state.get('fetched_verse'):
        st.divider()
        st.subheader("📖 Selected Verse")
        verse_text = st.session_state.get('fetched_verse', '')
        selected_surah = st.session_state.get('selected_surah', '')
        selected_ayah = st.session_state.get('selected_ayah', '')
        
        if verse_text:
            st.markdown(f"""
            <div style="
                background-color: #e8f5e9;
                padding: 20px;
                border-radius: 10px;
                border-left: 5px solid #1d4f31;
                font-size: 24px;
                text-align: right;
                direction: rtl;
                font-family: 'Arial', 'Tahoma', sans-serif;
                line-height: 2;
                color: #1d4f31;
            ">
                {verse_text}
            </div>
            """, unsafe_allow_html=True)
            if selected_surah and selected_ayah:
                st.caption(f"📍 Surah {selected_surah}, Ayah {selected_ayah}")
        else:
            st.info("👆 Select a verse to see the text")

    st.subheader('🎤 Record Your Recitation')
    
    if SOUNDDEVICE_AVAILABLE:
        st.caption('Click the button below to start recording. Speak clearly and naturally.')
        
        # Initialize recording state
        if 'recording_start_time' not in st.session_state:
            st.session_state['recording_start_time'] = None
        if 'audio_queue' not in st.session_state:
            st.session_state['audio_queue'] = None
        if 'recording_thread' not in st.session_state:
            st.session_state['recording_thread'] = None
        
        col1, col2, col3 = st.columns(3)
        with col1:
            if st.button('🔴 Start Recording', use_container_width=True, key='start_rec'):
                if not st.session_state.get('recording', False):
                    st.session_state['recording'] = True
                    st.session_state['recording_start_time'] = time.time()
                    st.session_state['audio_data'] = []
                    st.session_state['audio_queue'] = queue.Queue()
                    st.rerun()

        with col2:
            if st.button('⏹️ Stop Recording', use_container_width=True, key='stop_rec'):
                if st.session_state.get('recording', False):
                    st.session_state['recording'] = False
                    st.rerun()

        with col3:
            if st.button('🗑️ Clear Recording', use_container_width=True, key='clear_rec'):
                st.session_state['audio_data'] = None
                st.session_state['recording'] = False
                st.session_state['recording_start_time'] = None
                st.rerun()
        
        # Show recording status with timer
        if st.session_state.get('recording', False):
            elapsed_time = time.time() - st.session_state.get('recording_start_time', time.time())
            minutes = int(elapsed_time // 60)
            seconds = int(elapsed_time % 60)
            st.markdown(f"""
            <div style="
                background-color: #ffebee;
                padding: 15px;
                border-radius: 8px;
                border-left: 5px solid #f44336;
                text-align: center;
                margin: 10px 0;
            ">
                <h3 style="color: #1d4f31; margin: 0;">🔴 Recording... {minutes:02d}:{seconds:02d}</h3>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.caption('Upload your audio file below to analyze your recitation.')
        uploaded_file = st.file_uploader("Upload Audio File", type=['wav', 'mp3', 'm4a', 'ogg', 'flac'], key='audio_upload')
        if uploaded_file is not None:
            # Save uploaded file temporarily
            file_ext = uploaded_file.name.split(".")[-1] if "." in uploaded_file.name else 'wav'
            file_bytes = uploaded_file.getvalue()
            
            with tempfile.NamedTemporaryFile(delete=False, suffix=f'.{file_ext}') as tmp:
                tmp.write(file_bytes)
                tmp_path = tmp.name
                
                # Convert to numpy array for processing
                try:
                    audio_data, sr = librosa.load(tmp_path, sr=16000, mono=True)
                    st.session_state['audio_data'] = audio_data
                    st.success('✅ Audio file uploaded successfully!')
                    # Play audio from bytes
                    st.audio(file_bytes, format=f'audio/{file_ext}')
                except Exception as e:
                    st.error(f'Error loading audio file: {str(e)}')
                finally:
                    try:
                        if os.path.exists(tmp_path):
                            os.remove(tmp_path)
                    except:
                        pass

# Efficient real-time recording handler with non-blocking audio capture
if st.session_state.get('recording', False) and SOUNDDEVICE_AVAILABLE:
    SAMPLE_RATE = 16000
    MAX_DURATION = 60  # max 60 seconds per recording
    
    # Initialize recording thread state
    if 'recording_thread' not in st.session_state or st.session_state['recording_thread'] is None:
        st.session_state['recording_thread'] = None
        st.session_state['recording_complete'] = False
    
    # Start recording thread if not already running
    if st.session_state['recording_thread'] is None or not st.session_state['recording_thread'].is_alive():
        def record_audio():
            """Efficient non-blocking audio recording function"""
            try:
                audio_chunks = []
                total_samples = int(SAMPLE_RATE * MAX_DURATION)
                chunk_size = int(SAMPLE_RATE * 0.1)  # 100ms chunks for smooth recording
                
                with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype='float32', 
                                   blocksize=chunk_size, latency='low') as stream:
                    samples_recorded = 0
                    while st.session_state.get('recording', False) and samples_recorded < total_samples:
                        chunk, overflowed = stream.read(chunk_size)
                        if not overflowed:
                            audio_chunks.append(chunk.flatten())
                            samples_recorded += len(chunk)
                        time.sleep(0.05)  # Small delay for efficiency
                
                # Combine all chunks into single array
                if audio_chunks:
                    full_audio = np.concatenate(audio_chunks)
                    # Normalize audio
                    if full_audio.max() > 1.0 or full_audio.min() < -1.0:
                        full_audio = full_audio / np.max(np.abs(full_audio))
                    st.session_state['audio_data'] = full_audio
                    st.session_state['recording_complete'] = True
            except Exception as e:
                st.session_state['recording_error'] = str(e)
                st.session_state['recording'] = False
        
        # Start recording in background thread
        recording_thread = threading.Thread(target=record_audio, daemon=True)
        recording_thread.start()
        st.session_state['recording_thread'] = recording_thread
    
    # Auto-stop and process when recording is stopped
    if not st.session_state.get('recording', False) and st.session_state.get('recording_complete', False):
        if st.session_state.get('audio_data') is not None:
            st.success('✅ Recording saved successfully!')
        st.session_state['recording_complete'] = False
        st.session_state['recording_thread'] = None
    
    # Check for errors
    if 'recording_error' in st.session_state:
        st.error(f'❌ Recording failed: {st.session_state["recording_error"]}')
        st.info('💡 Make sure your microphone is connected and you have granted microphone permissions.')
        del st.session_state['recording_error']
        st.session_state['recording'] = False
        st.session_state['recording_thread'] = None

# Display recorded audio if available
if st.session_state.get('audio_data') is not None:
    audio_data = st.session_state.get('audio_data')
    
    try:
        # Ensure audio_data is a numpy array
        if not isinstance(audio_data, np.ndarray):
            audio_data = np.array(audio_data)
        
        # Flatten if multi-dimensional
        if len(audio_data.shape) > 1:
            audio_data = audio_data.flatten()
        
        # Normalize to [-1, 1] range if needed
        if audio_data.max() > 1.0 or audio_data.min() < -1.0:
            audio_data = audio_data / np.max(np.abs(audio_data))
        
        # Convert to int16 and create bytes
        audio_int16 = (audio_data * 32767).astype(np.int16)
        audio_bytes = audio_int16.tobytes()
        
        st.success('✅ Audio recorded successfully!')
        st.audio(audio_bytes, sample_rate=16000, format='audio/wav')
    except Exception as e:
        st.error(f'❌ Error processing audio: {str(e)}')
        st.info('💡 Please try recording again.')
else:
    st.info('ℹ️ No audio recorded yet. Use the buttons above to record.')

    st.divider()
    if st.button('🚀 Check Recitation', use_container_width=True, key='check_recitation'):
        audio_data = st.session_state.get('audio_data')
        
        if audio_data is None:
            st.error('❌ Please record audio first. Use the buttons above.')
        elif not st.session_state.get('fetched_verse', '').strip():
            st.error('❌ Please select a verse first.')
        else:
            st.session_state['should_check'] = True
    
    st.divider()

with tab3:
    if st.session_state.get('should_check'):
        audio_data = st.session_state.get('audio_data')
        correct_text = st.session_state.get('fetched_verse', '')
        
        if audio_data and correct_text:
            # Save recorded audio to temporary file
            import scipy.io.wavfile as wavfile
            
            try:
                # Ensure audio_data is a numpy array
                if not isinstance(audio_data, np.ndarray):
                    audio_data = np.array(audio_data)
                
                # Flatten if multi-dimensional
                if len(audio_data.shape) > 1:
                    audio_data = audio_data.flatten()
                
                # Normalize to [-1, 1] range if needed
                if audio_data.max() > 1.0 or audio_data.min() < -1.0:
                    audio_data = audio_data / np.max(np.abs(audio_data))
                
                with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as tmp:
                    tmp_path = tmp.name
                    # Normalize audio to appropriate range for 16-bit
                    audio_int16 = (audio_data * 32767).astype(np.int16)
                    wavfile.write(tmp_path, 16000, audio_int16)
            except Exception as e:
                st.error(f'❌ Error processing audio file: {str(e)}')
                st.info('💡 Please try recording again.')
                tmp_path = None
            
            if tmp_path:
                try:
                    with st.spinner('🔄 Analyzing your recitation...'):
                        transcription, duration = transcribe_file(tmp_path, model_name='tarteel-ai/whisper-base-ar-quran')
                except Exception as e:
                    st.error('❌ Transcription failed: ' + str(e))
                    st.info('💡 **Tip**: Make sure your audio is clear and you have enough storage for the model (~1GB+).')
                    transcription = ''
                    duration = 0.0
                finally:
                    try:
                        if tmp_path and os.path.exists(tmp_path):
                            os.remove(tmp_path)
                    except:
                        pass
            else:
                transcription = ''
                duration = 0.0
            
            if transcription:
                # Display results side by side
                result_col1, result_col2 = st.columns(2)
                
                with result_col1:
                    st.markdown("### 👂 What You Said")
                    st.info(transcription)
                
                with result_col2:
                    st.markdown("### ✅ Correct Text")
                    st.success(correct_text)
                
                st.divider()
                
                # Analysis
                st.subheader('📊 Analysis & Feedback')
                result = word_diff_score(correct_text, transcription)
                feedback = analyze_mistakes_and_provide_feedback(result)
                
                # Accuracy display with progress bar
                accuracy = result['accuracy']
                col_acc1, col_acc2 = st.columns([2, 1])
                with col_acc1:
                    st.progress(min(accuracy / 100, 1.0))
                with col_acc2:
                    st.markdown(f"## {accuracy}%")
                
                # Overall assessment with color coding
                assessment = feedback['overall_assessment']
                if accuracy >= 95:
                    st.success(f"### {assessment}")
                elif accuracy >= 85:
                    st.info(f"### {assessment}")
                elif accuracy >= 70:
                    st.warning(f"### {assessment}")
                else:
                    st.error(f"### {assessment}")
                
                # Specific feedback
                if feedback['specific_tips']:
                    st.subheader('🎯 Specific Feedback')
                    for i, tip in enumerate(feedback['specific_tips'], 1):
                        st.write(f"**{i}.** {tip}")
                
                # Improvement areas
                if feedback['improvement_areas']:
                    st.subheader('📚 Improvement Suggestions')
                    for area in feedback['improvement_areas']:
                        st.write(f"• {area}")
                
                # Detailed differences (collapsible)
                with st.expander("🔍 View Detailed Analysis"):
                    st.write('Word-by-word comparison:')
                    for op, tw, hw in result['ops']:
                        status = "✅" if op == 'equal' else "❌"
                        st.write(f"{status} **{op.upper()}** — Expected: _{' '.join(tw) or '(none)'}_  |  Heard: _{' '.join(hw) or '(none)'}_")
                
                st.divider()
                
                # Action buttons
                col_action1, col_action2 = st.columns(2)
                with col_action1:
                    if st.button('🔄 Try Again', use_container_width=True):
                        st.session_state['audio_data'] = None
                        st.session_state['should_check'] = False
                        st.rerun()
                
                with col_action2:
                    if st.button('📖 Choose Different Verse', use_container_width=True):
                        st.session_state['audio_data'] = None
                        st.session_state['should_check'] = False
                        st.rerun()
    else:
        st.info("📌 Complete the steps above to see your analysis here.")
