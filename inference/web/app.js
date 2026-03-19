let audioContext;
let processor;
let input;
let globalStream;
let socket;
let currentLang = 'hindi';
let isRecording = false;

const recordBtn = document.getElementById('record-btn');
const recordText = document.getElementById('record-text');
const liveText = document.getElementById('live-text');
const logList = document.getElementById('log-list');
const langBtns = document.querySelectorAll('.lang-btn');

langBtns.forEach(btn => {
    btn.addEventListener('click', () => {
        if (isRecording) {
            alert('Please stop recording before switching languages');
            return;
        }
        langBtns.forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        currentLang = btn.dataset.lang;
    });
});

async function startRecording() {
    try {
        const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
        globalStream = stream;
        
        audioContext = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: 16000 });
        input = audioContext.createMediaStreamSource(stream);
        
        // Use a ScriptProcessorNode or AudioWorklet for simplicity
        // ScriptProcessor is deprecated but widely supported for quick prototypes
        processor = audioContext.createScriptProcessor(4096, 1, 1);
        
        input.connect(processor);
        processor.connect(audioContext.destination);

        // Connect WebSocket
        const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
        socket = new WebSocket(`${protocol}//${window.location.host}/ws/transcribe/${currentLang}`);

        socket.onopen = () => {
            console.log('WS Connected');
            isRecording = true;
            recordBtn.classList.add('recording');
            recordText.innerText = 'Stop Listening';
        };

        socket.onmessage = (event) => {
            const data = JSON.parse(event.data);
            if (data.text) {
                liveText.innerText = data.text;
                liveText.classList.remove('placeholder');
                addToLog(data.text);
            }
        };

        processor.onaudioprocess = (e) => {
            if (!isRecording || socket.readyState !== WebSocket.OPEN) return;
            
            const pcmData = e.inputBuffer.getChannelData(0);
            // Send raw PCM (FastAPI/python will normalize if needed)
            socket.send(pcmData.buffer);
        };

    } catch (err) {
        console.error('Error accessing microphone:', err);
        alert('Could not access microphone');
    }
}

function normalizeAudio(samples) {
    let max = 0;
    for (let i = 0; i < samples.length; i++) {
        const abs = Math.abs(samples[i]);
        if (abs > max) max = abs;
    }
    
    if (max > 0) {
        for (let i = 0; i < samples.length; i++) {
            samples[i] = samples[i] / max;
        }
    }
    return samples;
}

function stopRecording() {
    isRecording = false;
    if (socket) socket.close();
    if (processor) processor.disconnect();
    if (input) input.disconnect();
    if (audioContext) audioContext.close();
    if (globalStream) globalStream.getTracks().forEach(t => t.stop());
    
    recordBtn.classList.remove('recording');
    recordText.innerText = 'Start Listening';
}

recordBtn.addEventListener('click', () => {
    if (isRecording) {
        stopRecording();
    } else {
        startRecording();
    }
});

function addToLog(text) {
    const now = new Date();
    const time = now.getHours().toString().padStart(2, '0') + ':' + 
                 now.getMinutes().toString().padStart(2, '0') + ':' + 
                 now.getSeconds().toString().padStart(2, '0');
    
    const div = document.createElement('div');
    div.className = 'log-item';
    div.innerHTML = `<span class="log-time">[${time}]</span> ${text}`;
    
    logList.insertBefore(div, logList.firstChild);
}
