import React, { useEffect, useRef, useState } from 'react';

const AudioCapture = ({ active, onMetrics, wsUrl = 'ws://localhost:8000/ws/audio' }) => {
    const [isRecording, setIsRecording] = useState(false);
    const [error, setError] = useState(null);
    const wsRef = useRef(null);
    const audioContextRef = useRef(null);
    const processorRef = useRef(null);
    const inputRef = useRef(null);
    const streamRef = useRef(null);

    useEffect(() => {
        if (active) {
            startCapture();
        } else {
            stopCapture();
        }
        return () => stopCapture();
    }, [active]);

    const floatTo16BitPCM = (float32Array) => {
        const buffer = new ArrayBuffer(float32Array.length * 2);
        const view = new DataView(buffer);
        for (let i = 0; i < float32Array.length; i++) {
            const clamped = Math.max(-1, Math.min(1, float32Array[i]));
            view.setInt16(i * 2, clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff, true);
        }
        return buffer;
    };

    const startCapture = async () => {
        try {
            setError(null);
            const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
            streamRef.current = stream;
            setIsRecording(true);

            const ws = new WebSocket(wsUrl);
            ws.binaryType = 'arraybuffer';
            wsRef.current = ws;

            ws.onmessage = (event) => {
                try {
                    const data = JSON.parse(event.data);
                    if (onMetrics) onMetrics(data);
                } catch {
                    // Ignore non-JSON messages
                }
            };

            ws.onerror = () => setError('Audio WebSocket connection error');

            const AudioCtx = window.AudioContext || window.webkitAudioContext;
            const audioContext = new AudioCtx({ sampleRate: 16000 });
            audioContextRef.current = audioContext;

            const source = audioContext.createMediaStreamSource(stream);
            inputRef.current = source;

            const processor = audioContext.createScriptProcessor(4096, 1, 1);
            processorRef.current = processor;

            processor.onaudioprocess = (e) => {
                if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
                    const inputData = e.inputBuffer.getChannelData(0);
                    wsRef.current.send(floatTo16BitPCM(inputData));
                }
            };

            source.connect(processor);
            processor.connect(audioContext.destination);
        } catch (err) {
            setError(err.message || 'Microphone access denied');
            setIsRecording(false);
        }
    };

    const stopCapture = () => {
        if (processorRef.current) {
            processorRef.current.disconnect();
            processorRef.current = null;
        }
        if (inputRef.current) {
            inputRef.current.disconnect();
            inputRef.current = null;
        }
        if (audioContextRef.current) {
            audioContextRef.current.close().catch(() => {});
            audioContextRef.current = null;
        }
        if (streamRef.current) {
            streamRef.current.getTracks().forEach((track) => track.stop());
            streamRef.current = null;
        }
        if (wsRef.current) {
            wsRef.current.close();
            wsRef.current = null;
        }
        setIsRecording(false);
    };

    return (
        <div className="audio-capture">
            <span>Mic Status: {isRecording ? 'Streaming' : 'Idle'}</span>
            {error && <p style={{ color: '#ef4444' }}>{error}</p>}
        </div>
    );
};

export default AudioCapture;
