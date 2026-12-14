import io
import numpy as np

try:
    import librosa
except ImportError:
    librosa = None

try:
    import soundfile as sf
except ImportError:
    sf = None


class AudioAnalyzer:
    def __init__(self, sample_rate=16000, speech_rms_threshold=0.015):
        self.sample_rate = sample_rate
        self.speech_rms_threshold = speech_rms_threshold

    def analyze_audio_chunk(self, audio_data):
        """
        Analyzes raw audio bytes/array:
        1. Noise level (decibels)
        2. Speech vs silence ratio
        3. Sound activity patterns

        Returns engagement metrics
        """
        try:
            # Convert bytes to float32 numpy array if needed
            if isinstance(audio_data, bytes):
                if sf is not None and audio_data[:4] in (b"RIFF", b"fLaC", b"OggS"):
                    y, _ = sf.read(io.BytesIO(audio_data), dtype="float32", always_2d=False)
                    if y.ndim > 1:
                        y = np.mean(y, axis=1)
                else:
                    # Ensure even byte length for 16-bit PCM
                    usable_len = len(audio_data) - (len(audio_data) % 2)
                    if usable_len <= 0:
                        return None
                    y = np.frombuffer(audio_data[:usable_len], dtype=np.int16).astype(np.float32) / 32768.0
            else:
                y = np.asarray(audio_data, dtype=np.float32)

            if len(y) == 0:
                return None

            rms = float(np.sqrt(np.mean(np.square(y)) + 1e-12))
            noise_level_db = float(20.0 * np.log10(max(rms, 1e-7)))
            # Normalize dB from [-70, 0] into [0, 100] relative loudness scale
            loudness_score = float(np.clip((noise_level_db + 70.0) / 70.0 * 100.0, 0.0, 100.0))

            # Frame-level energy to compute speech vs silence ratio
            frame_size = max(160, min(512, len(y)))
            num_frames = max(1, len(y) // frame_size)
            trimmed = y[: num_frames * frame_size].reshape(num_frames, frame_size)
            frame_rms = np.sqrt(np.mean(np.square(trimmed), axis=1))
            active_frames = np.sum(frame_rms > self.speech_rms_threshold)
            speech_ratio = float(active_frames / num_frames)

            # Zero-crossing rate helps distinguish voiced speech from background hum
            zcr = float(np.mean(np.abs(np.diff(np.signbit(y).astype(np.int8)))))

            spectral_centroid = None
            if librosa is not None and len(y) >= 512:
                try:
                    centroid = librosa.feature.spectral_centroid(y=y, sr=self.sample_rate)
                    spectral_centroid = round(float(np.mean(centroid)), 2)
                except Exception:
                    spectral_centroid = None

            if speech_ratio >= 0.45:
                audio_status = "Active"
            elif speech_ratio >= 0.15:
                audio_status = "Normal"
            elif noise_level_db > -20.0:
                audio_status = "Noisy"
            else:
                audio_status = "Quiet"

            return {
                "rms": round(rms, 5),
                "noise_level_db": round(noise_level_db, 2),
                "loudness_score": round(loudness_score, 2),
                "speech_ratio": round(speech_ratio, 3),
                "zero_crossing_rate": round(zcr, 4),
                "spectral_centroid": spectral_centroid,
                "is_speech": speech_ratio >= 0.15,
                "audio_status": audio_status,
            }
        except Exception as e:
            return {"error": str(e), "audio_status": "Error", "is_speech": False, "speech_ratio": 0.0, "noise_level_db": -70.0}
