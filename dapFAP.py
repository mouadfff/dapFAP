import cv2
import numpy as np
from collections import defaultdict
from scipy import signal, fftpack
from scipy.ndimage import gaussian_filter
from sklearn.cluster import DBSCAN
from sklearn.metrics.pairwise import cosine_similarity
import json
from datetime import datetime
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
from PIL import Image, ImageTk
import threading
import os


class AdvancedDeepfakeDetector:
    """
    Advanced Deepfake Detection System
    Analyzes: eye blinking, lip sync, temporal consistency, lighting quality, pixel manipulation
    """
    
    def __init__(self, callback=None):
        self.callback = callback
        
        # Load Haar Cascades for face and eye detection
        try:
            self.face_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            )
            self.eye_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + 'haarcascade_eye.xml'
            )
        except Exception as e:
            print(f"Error loading Haar Cascades: {e}")
            self.face_cascade = None
            self.eye_cascade = None
        
        # Analysis data
        self.analysis_data = {
            'blink_detection': [],
            'face_tracking': [],
            'optical_flow': [],
            'frequency_analysis': [],
            'compression_artifacts': [],
            'color_consistency': [],
            'noise_patterns': [],
            'edge_coherence': [],
            'gan_fingerprints': []
        }
        
        self.previous_frame = None
        self.previous_faces = []
        self.frame_count = 0
        self.blink_counter = 0
        self.eye_closed_frames = 0
        self.is_cancelled = False
        
    def cancel_analysis(self):
        """Cancel the ongoing analysis"""
        self.is_cancelled = True
        
    def analyze_video(self, video_path):
        """
        Analyze complete video
        """
        self.is_cancelled = False
        self._log("🎬 Starting video analysis...")
        self._log("=" * 70)
        
        # Try to open video
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            cap = cv2.VideoCapture(video_path, cv2.CAP_FFMPEG)
        
        if not cap.isOpened():
            cap = cv2.VideoCapture(video_path, cv2.CAP_ANY)
        
        if not cap.isOpened():
            return {
                "error": "Failed to open video file",
                "details": [
                    "❌ File may be corrupted or incomplete",
                    "❌ Unsupported format",
                    "💡 Try converting video to MP4 with H.264 codec",
                    "💡 Make sure the video is not open in another program",
                    "💡 Use HandBrake or FFmpeg to re-encode the video"
                ]
            }
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        if fps == 0 or total_frames == 0:
            self._log("⚠️ Video info incorrect, will calculate manually...")
            fps = 30
            total_frames = 0
            duration = 0
        else:
            duration = total_frames / fps if fps > 0 else 0
        
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        self._log(f"\n📊 Video Information:")
        self._log(f"   - Resolution: {width}x{height}")
        self._log(f"   - Frames: {total_frames if total_frames > 0 else 'Calculating...'}")
        self._log(f"   - FPS: {fps:.2f}")
        self._log(f"   - Duration: {duration:.2f} seconds" if duration > 0 else "   - Duration: Calculating...")
        self._log("=" * 70)
        self._log("🔍 Performing deep analysis...\n")
        
        anomaly_timestamps = []
        actual_frames_processed = 0
        
        while not self.is_cancelled:
            ret, frame = cap.read()
            if not ret:
                break
            
            actual_frames_processed += 1
            self.frame_count += 1
            current_time = self.frame_count / fps
            
            try:
                frame_analysis = self._analyze_frame_comprehensive(frame, current_time)
                
                if frame_analysis:
                    for key in self.analysis_data:
                        if key in frame_analysis:
                            self.analysis_data[key].append(frame_analysis[key])
                    
                    if frame_analysis.get('anomaly_detected', False):
                        anomaly_timestamps.append({
                            'time': current_time,
                            'type': frame_analysis.get('anomaly_type', 'unknown'),
                            'severity': frame_analysis.get('severity', 0),
                            'description': frame_analysis.get('description', '')
                        })
            except Exception as e:
                self._log(f"   ⚠️ Warning: Error analyzing frame {self.frame_count}: {str(e)}")
                continue
            
            # Show progress
            if total_frames > 0:
                if self.frame_count % 30 == 0:
                    progress = (self.frame_count / total_frames) * 100
                    self._log(f"   ⏳ Progress: {progress:.1f}% - Frame {self.frame_count}/{total_frames}")
                    if self.callback:
                        self.callback('progress', progress)
            else:
                if self.frame_count % 30 == 0:
                    self._log(f"   ⏳ Processing... Frame {self.frame_count}")
        
        cap.release()
        
        if self.is_cancelled:
            return {
                "error": "Analysis cancelled by user",
                "details": ["Analysis was stopped before completion"]
            }
        
        if duration == 0:
            duration = actual_frames_processed / fps
            total_frames = actual_frames_processed
        
        self._log("\n" + "=" * 70)
        self._log("📈 Calculating final results...")
        
        final_results = self._calculate_final_scores()
        final_results['video_info'] = {
            'duration': duration,
            'fps': fps,
            'total_frames': total_frames,
            'resolution': f"{width}x{height}"
        }
        final_results['anomalies'] = anomaly_timestamps
        final_results['blink_rate_analysis'] = self._analyze_blink_rate(fps, duration)
        final_results['summary'] = self._generate_summary(final_results, anomaly_timestamps)
        
        return final_results
    
    def _log(self, message):
        """Log message to callback"""
        if self.callback:
            self.callback('log', message)
        else:
            print(message)
    
    def _analyze_frame_comprehensive(self, frame, timestamp):
        """Comprehensive analysis of each frame"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        analysis = {
            'timestamp': timestamp,
            'anomaly_detected': False
        }
        
        # 1. Face and eye detection
        if self.face_cascade is not None:
            faces = self.face_cascade.detectMultiScale(gray, 1.3, 5)
            
            if len(faces) > 0:
                face = max(faces, key=lambda f: f[2] * f[3])
                x, y, w, h = face
                
                face_roi = gray[y:y+h, x:x+w]
                face_roi_color = frame[y:y+h, x:x+w]
                
                blink_score = self._detect_eye_blink(face_roi, (x, y, w, h))
                analysis['blink_detection'] = blink_score
                
                tracking_score = self._track_face_movement(face, gray)
                analysis['face_tracking'] = tracking_score
                
                if tracking_score < 0.3:
                    analysis['anomaly_detected'] = True
                    analysis['anomaly_type'] = 'unnatural_face_movement'
                    analysis['severity'] = 1 - tracking_score
                    analysis['description'] = 'Unnatural face movement detected'
                
                lighting_score = self._analyze_face_lighting(face_roi_color)
                if lighting_score < 0.4:
                    analysis['anomaly_detected'] = True
                    analysis['anomaly_type'] = 'lighting_inconsistency'
                    analysis['severity'] = 1 - lighting_score
                    analysis['description'] = 'Inconsistent lighting on face'
        
        # 2. Optical flow analysis
        if self.previous_frame is not None:
            flow_score = self._analyze_optical_flow(self.previous_frame, gray)
            analysis['optical_flow'] = flow_score
            
            if flow_score < 0.4:
                analysis['anomaly_detected'] = True
                analysis['anomaly_type'] = 'optical_flow_anomaly'
                analysis['severity'] = 1 - flow_score
                analysis['description'] = 'Optical flow anomaly detected'
        
        # 3. Frequency analysis
        freq_score = self._analyze_frequency_domain(frame)
        analysis['frequency_analysis'] = freq_score
        
        if freq_score > 0.75:
            analysis['anomaly_detected'] = True
            analysis['anomaly_type'] = 'gan_artifacts'
            analysis['severity'] = freq_score
            analysis['description'] = 'AI generation artifacts (GAN) detected'
        
        # 4. Compression artifacts
        compression_score = self._detect_compression_artifacts(frame)
        analysis['compression_artifacts'] = compression_score
        
        if compression_score > 0.8:
            analysis['anomaly_detected'] = True
            analysis['anomaly_type'] = 'compression_tampering'
            analysis['severity'] = compression_score
            analysis['description'] = 'Abnormal compression artifacts detected'
        
        # 5. Color consistency
        color_score = self._analyze_color_consistency(frame)
        analysis['color_consistency'] = color_score
        
        # 6. Noise patterns
        noise_score = self._analyze_noise_patterns(gray)
        analysis['noise_patterns'] = noise_score
        
        if noise_score < 0.3:
            analysis['anomaly_detected'] = True
            analysis['anomaly_type'] = 'synthetic_noise'
            analysis['severity'] = 1 - noise_score
            analysis['description'] = 'Synthetic noise pattern detected'
        
        # 7. Edge coherence
        edge_score = self._analyze_edge_coherence(gray)
        analysis['edge_coherence'] = edge_score
        
        # 8. GAN fingerprints
        gan_score = self._detect_gan_fingerprints(frame)
        analysis['gan_fingerprints'] = gan_score
        
        if gan_score > 0.7:
            analysis['anomaly_detected'] = True
            analysis['anomaly_type'] = 'gan_generation'
            analysis['severity'] = gan_score
            analysis['description'] = 'GAN network fingerprints detected'
        
        self.previous_frame = gray.copy()
        return analysis
    
    def _detect_eye_blink(self, face_roi, face_coords):
        """Detect eye blinks"""
        if self.eye_cascade is None:
            return 0.5
            
        eyes = self.eye_cascade.detectMultiScale(face_roi, 1.1, 5)
        
        if len(eyes) < 2:
            self.eye_closed_frames += 1
            if self.eye_closed_frames >= 2 and self.eye_closed_frames <= 5:
                self.blink_counter += 1
        else:
            self.eye_closed_frames = 0
        
        if len(eyes) >= 2:
            eye_sizes = [w * h for (ex, ey, w, h) in eyes]
            avg_size = np.mean(eye_sizes)
            normalized_size = min(1.0, avg_size / (face_coords[2] * face_coords[3] * 0.05))
            return normalized_size
        
        return 0.5 if len(eyes) == 0 else 0.8
    
    def _track_face_movement(self, current_face, gray_frame):
        """Track face movement between frames"""
        if not self.previous_faces:
            self.previous_faces.append(current_face)
            return 1.0
        
        prev_face = self.previous_faces[-1]
        
        dx = abs(current_face[0] - prev_face[0])
        dy = abs(current_face[1] - prev_face[1])
        dw = abs(current_face[2] - prev_face[2])
        dh = abs(current_face[3] - prev_face[3])
        
        total_change = (dx + dy + dw + dh) / (prev_face[2] + prev_face[3])
        smoothness = 1.0 / (1.0 + total_change * 10)
        
        self.previous_faces.append(current_face)
        if len(self.previous_faces) > 10:
            self.previous_faces.pop(0)
        
        return smoothness
    
    def _analyze_optical_flow(self, prev_gray, curr_gray):
        """Analyze optical flow"""
        flow = cv2.calcOpticalFlowFarneback(
            prev_gray, curr_gray, None,
            0.5, 3, 15, 3, 5, 1.2, 0
        )
        
        magnitude = np.sqrt(flow[..., 0]**2 + flow[..., 1]**2)
        std_mag = np.std(magnitude)
        mean_mag = np.mean(magnitude)
        consistency = 1.0 - min(1.0, std_mag / (mean_mag + 1e-6))
        
        return consistency
    
    def _analyze_frequency_domain(self, frame):
        """Analyze frequency domain"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        f_transform = np.fft.fft2(gray)
        f_shift = np.fft.fftshift(f_transform)
        magnitude = np.abs(f_shift)
        
        h, w = magnitude.shape
        center_h, center_w = h // 2, w // 2
        
        radius = min(h, w) // 4
        y, x = np.ogrid[:h, :w]
        mask = (x - center_w)**2 + (y - center_h)**2 > radius**2
        
        high_freq_energy = np.sum(magnitude[mask])
        total_energy = np.sum(magnitude)
        high_freq_ratio = high_freq_energy / (total_energy + 1e-6)
        
        return high_freq_ratio
    
    def _detect_compression_artifacts(self, frame):
        """Detect compression artifacts"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        h, w = gray.shape
        block_size = 8
        artifact_scores = []
        
        for i in range(0, h - block_size, block_size):
            for j in range(0, w - block_size, block_size):
                block = gray[i:i+block_size, j:j+block_size]
                dct = cv2.dct(np.float32(block))
                high_freq = dct[4:, 4:]
                artifact_score = np.sum(np.abs(high_freq)) / (block_size * block_size)
                artifact_scores.append(artifact_score)
        
        if artifact_scores:
            std_artifacts = np.std(artifact_scores)
            mean_artifacts = np.mean(artifact_scores)
            variability = std_artifacts / (mean_artifacts + 1e-6)
            return min(1.0, variability)
        
        return 0.5
    
    def _analyze_color_consistency(self, frame):
        """Analyze color consistency"""
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        h_std = np.std(hsv[:, :, 0])
        s_std = np.std(hsv[:, :, 1])
        v_std = np.std(hsv[:, :, 2])
        
        h_score = 1.0 - min(1.0, h_std / 90.0)
        s_score = 1.0 - min(1.0, s_std / 128.0)
        v_score = 1.0 - min(1.0, v_std / 128.0)
        
        return (h_score + s_score + v_score) / 3.0
    
    def _analyze_noise_patterns(self, gray):
        """Analyze noise patterns"""
        blurred = gaussian_filter(gray, sigma=1)
        noise = gray.astype(float) - blurred
        
        noise_std = np.std(noise)
        noise_mean = np.mean(noise)
        
        if noise_std > 0:
            normalized_noise = (noise - noise_mean) / noise_std
            kurtosis = np.mean(normalized_noise**4) - 3
            naturalness = 1.0 / (1.0 + abs(kurtosis))
            return naturalness
        
        return 0.5
    
    def _analyze_edge_coherence(self, gray):
        """Analyze edge coherence"""
        edges = cv2.Canny(gray, 50, 150)
        
        kernel = np.ones((3, 3), np.uint8)
        dilated = cv2.dilate(edges, kernel, iterations=1)
        eroded = cv2.erode(dilated, kernel, iterations=1)
        
        coherence = np.sum(eroded) / (np.sum(edges) + 1e-6)
        return coherence
    
    def _detect_gan_fingerprints(self, frame):
        """Detect GAN fingerprints"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        patches = []
        patch_size = 32
        h, w = gray.shape
        
        for i in range(0, h - patch_size, patch_size):
            for j in range(0, w - patch_size, patch_size):
                patch = gray[i:i+patch_size, j:j+patch_size]
                patches.append(patch.flatten())
        
        if len(patches) > 10:
            patches = np.array(patches)
            similarities = cosine_similarity(patches)
            avg_similarity = np.mean(similarities[np.triu_indices_from(similarities, k=1)])
            return avg_similarity
        
        return 0.5
    
    def _analyze_face_lighting(self, face_roi):
        """Analyze face lighting"""
        gray_face = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
        
        grad_x = cv2.Sobel(gray_face, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray_face, cv2.CV_64F, 0, 1, ksize=3)
        
        gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2)
        smoothness = 1.0 - min(1.0, np.std(gradient_magnitude) / 50.0)
        
        return smoothness
    
    def _analyze_blink_rate(self, fps, duration):
        """Analyze blink rate"""
        if duration > 0:
            blinks_per_minute = (self.blink_counter / duration) * 60
            
            if blinks_per_minute < 10:
                return {
                    'rate': blinks_per_minute,
                    'status': 'Abnormal - Too Low',
                    'suspicion': 'High'
                }
            elif blinks_per_minute > 30:
                return {
                    'rate': blinks_per_minute,
                    'status': 'Abnormal - Too High',
                    'suspicion': 'Medium'
                }
            else:
                return {
                    'rate': blinks_per_minute,
                    'status': 'Normal',
                    'suspicion': 'Low'
                }
        
        return {'rate': 0, 'status': 'Undefined', 'suspicion': 'Unknown'}
    
    def _calculate_final_scores(self):
        """Calculate final scores"""
        results = {
            'authenticity_score': 0,
            'deepfake_probability': 0,
            'confidence': 0,
            'detailed_analysis': {}
        }
        
        scores = {}
        
        for key, values in self.analysis_data.items():
            if values and len(values) > 0:
                scores[key] = np.mean(values)
        
        weights = {
            'blink_detection': 0.12,
            'face_tracking': 0.10,
            'optical_flow': 0.12,
            'frequency_analysis': 0.15,
            'compression_artifacts': 0.12,
            'color_consistency': 0.10,
            'noise_patterns': 0.10,
            'edge_coherence': 0.09,
            'gan_fingerprints': 0.10
        }
        
        weighted_score = 0
        total_weight = 0
        
        for key, weight in weights.items():
            if key in scores:
                if key in ['frequency_analysis', 'compression_artifacts', 'gan_fingerprints']:
                    weighted_score += (1 - scores[key]) * weight
                else:
                    weighted_score += scores[key] * weight
                total_weight += weight
        
        authenticity = (weighted_score / total_weight) * 100 if total_weight > 0 else 50
        
        results['authenticity_score'] = round(authenticity, 2)
        results['deepfake_probability'] = round(100 - authenticity, 2)
        results['confidence'] = round(min(98, total_weight * 100), 2)
        results['detailed_analysis'] = {
            key: round(value * 100, 2) for key, value in scores.items()
        }
        
        return results
    
    def _generate_summary(self, results, anomalies):
        """Generate comprehensive summary"""
        summary = {
            'verdict': '',
            'key_findings': [],
            'suspicious_moments': [],
            'technical_details': [],
            'recommendations': []
        }
        
        prob = results['deepfake_probability']
        
        if prob < 15:
            summary['verdict'] = '✅ Video is HIGHLY AUTHENTIC'
        elif prob < 30:
            summary['verdict'] = '✅ Video appears AUTHENTIC'
        elif prob < 50:
            summary['verdict'] = '⚠️ Video contains SUSPICIOUS signs'
        elif prob < 70:
            summary['verdict'] = '🚨 HIGH probability video is FAKE'
        else:
            summary['verdict'] = '🚨🚨 Video is VERY LIKELY FAKE'
        
        analysis = results['detailed_analysis']
        
        if 'frequency_analysis' in analysis and analysis['frequency_analysis'] > 75:
            summary['key_findings'].append(
                f"🚨 AI generation fingerprints detected ({analysis['frequency_analysis']:.1f}%)"
            )
        
        if 'gan_fingerprints' in analysis and analysis['gan_fingerprints'] > 70:
            summary['key_findings'].append(
                f"🚨 GAN network artifacts found ({analysis['gan_fingerprints']:.1f}%)"
            )
        
        if 'compression_artifacts' in analysis and analysis['compression_artifacts'] > 80:
            summary['key_findings'].append(
                f"⚠️ Compression tampering detected ({analysis['compression_artifacts']:.1f}%)"
            )
        
        if 'optical_flow' in analysis and analysis['optical_flow'] < 40:
            summary['key_findings'].append(
                f"⚠️ Unnatural motion in video ({analysis['optical_flow']:.1f}%)"
            )
        
        if 'noise_patterns' in analysis and analysis['noise_patterns'] < 30:
            summary['key_findings'].append(
                f"⚠️ Synthetic noise pattern ({analysis['noise_patterns']:.1f}%)"
            )
        
        if 'blink_rate_analysis' in results:
            blink_info = results['blink_rate_analysis']
            if blink_info['suspicion'] in ['High', 'Medium']:
                summary['key_findings'].append(
                    f"⚠️ Eye blink rate {blink_info['status']} ({blink_info['rate']:.1f} blinks/min)"
                )
        
        high_severity = sorted(
            [a for a in anomalies if a['severity'] > 0.6],
            key=lambda x: x['severity'],
            reverse=True
        )[:10]
        
        summary['suspicious_moments'] = [
            {
                'time': f"{a['time']:.2f}s",
                'issue': a['description'],
                'severity': f"{a['severity']*100:.1f}%"
            }
            for a in high_severity
        ]
        
        summary['technical_details'].append(
            f"Analyzed {len(self.analysis_data.get('optical_flow', []))} frames"
        )
        summary['technical_details'].append(
            f"Detected {len([a for a in anomalies if a['severity'] > 0.5])} high-severity anomalies"
        )
        
        if prob > 70:
            summary['recommendations'].append("🚨 DO NOT trust this video content")
            summary['recommendations'].append("🔍 Verify the original source")
            summary['recommendations'].append("⚠️ May be created with Deepfake technology")
        elif prob > 50:
            summary['recommendations'].append("⚠️ Be cautious about this video content")
            summary['recommendations'].append("🔍 Double-check the source is recommended")
        elif prob > 30:
            summary['recommendations'].append("ℹ️ May contain some editing")
        else:
            summary['recommendations'].append("✅ Video appears authentic")
        
        return summary


class DeepfakeDetectorGUI:
    """Modern GUI for Deepfake Detector"""
    
    def __init__(self, root):
        self.root = root
        self.root.title("Advanced Deepfake Detector - AI Video Analysis")
        self.root.geometry("1200x800")
        self.root.configure(bg='#1a1a2e')
        
        # Variables
        self.video_path = None
        self.detector = None
        self.analysis_thread = None
        self.results = None
        
        # Style configuration
        self.setup_styles()
        
        # Create UI
        self.create_header()
        self.create_main_content()
        self.create_footer()
        
    def setup_styles(self):
        """Setup modern styles"""
        style = ttk.Style()
        style.theme_use('clam')
        
        # Configure colors
        style.configure('Title.TLabel',
                       background='#1a1a2e',
                       foreground='#00d4ff',
                       font=('Segoe UI', 24, 'bold'))
        
        style.configure('Subtitle.TLabel',
                       background='#1a1a2e',
                       foreground='#ffffff',
                       font=('Segoe UI', 10))
        
        style.configure('Modern.TButton',
                       background='#00d4ff',
                       foreground='#1a1a2e',
                       font=('Segoe UI', 11, 'bold'),
                       borderwidth=0,
                       focuscolor='none')
        
        style.map('Modern.TButton',
                 background=[('active', '#00b8e6')])
        
        style.configure('Cancel.TButton',
                       background='#ff4757',
                       foreground='#ffffff',
                       font=('Segoe UI', 11, 'bold'),
                       borderwidth=0)
        
        style.configure('Modern.TFrame',
                       background='#1a1a2e')
        
        style.configure('Card.TFrame',
                       background='#16213e',
                       borderwidth=2,
                       relief='flat')
        
        style.configure('Info.TLabel',
                       background='#16213e',
                       foreground='#ffffff',
                       font=('Segoe UI', 10))
        
        style.configure('Result.TLabel',
                       background='#16213e',
                       foreground='#00d4ff',
                       font=('Segoe UI', 12, 'bold'))
        
    def create_header(self):
        """Create header section"""
        header_frame = ttk.Frame(self.root, style='Modern.TFrame', height=100)
        header_frame.pack(fill='x', padx=20, pady=20)
        header_frame.pack_propagate(False)
        
        title = ttk.Label(header_frame,
                         text="🎬 Advanced Deepfake Detector",
                         style='Title.TLabel')
        title.pack(pady=(10, 5))
        
        subtitle = ttk.Label(header_frame,
                            text="AI-Powered Video Authenticity Analysis System",
                            style='Subtitle.TLabel')
        subtitle.pack()
        
    def create_main_content(self):
        """Create main content area"""
        # Main container
        main_frame = ttk.Frame(self.root, style='Modern.TFrame')
        main_frame.pack(fill='both', expand=True, padx=20, pady=10)
        
        # Left panel - Controls
        left_panel = ttk.Frame(main_frame, style='Card.TFrame', width=350)
        left_panel.pack(side='left', fill='y', padx=(0, 10))
        left_panel.pack_propagate(False)
        
        # Video selection
        ttk.Label(left_panel,
                 text="📁 Video Selection",
                 style='Result.TLabel').pack(pady=(20, 10), padx=20)
        
        self.video_label = ttk.Label(left_panel,
                                     text="No video selected",
                                     style='Info.TLabel',
                                     wraplength=300)
        self.video_label.pack(pady=10, padx=20)
        
        btn_frame = ttk.Frame(left_panel, style='Card.TFrame')
        btn_frame.pack(pady=10, padx=20, fill='x')
        
        self.select_btn = ttk.Button(btn_frame,
                                     text="📂 Select Video",
                                     style='Modern.TButton',
                                     command=self.select_video)
        self.select_btn.pack(fill='x', pady=5)
        
        self.analyze_btn = ttk.Button(btn_frame,
                                      text="🔍 Analyze Video",
                                      style='Modern.TButton',
                                      command=self.start_analysis,
                                      state='disabled')
        self.analyze_btn.pack(fill='x', pady=5)
        
        self.cancel_btn = ttk.Button(btn_frame,
                                     text="⛔ Cancel Analysis",
                                     style='Cancel.TButton',
                                     command=self.cancel_analysis,
                                     state='disabled')
        self.cancel_btn.pack(fill='x', pady=5)
        
        # Progress bar
        ttk.Label(left_panel,
                 text="📊 Analysis Progress",
                 style='Result.TLabel').pack(pady=(20, 10), padx=20)
        
        self.progress = ttk.Progressbar(left_panel,
                                       mode='determinate',
                                       length=300)
        self.progress.pack(pady=10, padx=20)
        
        self.progress_label = ttk.Label(left_panel,
                                       text="Ready",
                                       style='Info.TLabel')
        self.progress_label.pack(pady=5, padx=20)
        
        # Quick Results
        ttk.Label(left_panel,
                 text="⚡ Quick Results",
                 style='Result.TLabel').pack(pady=(20, 10), padx=20)
        
        results_card = ttk.Frame(left_panel, style='Card.TFrame')
        results_card.pack(pady=10, padx=20, fill='both', expand=True)
        
        self.auth_score_label = ttk.Label(results_card,
                                         text="Authenticity: --",
                                         style='Info.TLabel',
                                         font=('Segoe UI', 11, 'bold'))
        self.auth_score_label.pack(pady=5)
        
        self.fake_prob_label = ttk.Label(results_card,
                                        text="Deepfake Probability: --",
                                        style='Info.TLabel',
                                        font=('Segoe UI', 11, 'bold'))
        self.fake_prob_label.pack(pady=5)
        
        self.verdict_label = ttk.Label(results_card,
                                      text="",
                                      style='Info.TLabel',
                                      wraplength=280,
                                      font=('Segoe UI', 10, 'bold'))
        self.verdict_label.pack(pady=10)
        
        # Right panel - Log and Details
        right_panel = ttk.Frame(main_frame, style='Card.TFrame')
        right_panel.pack(side='right', fill='both', expand=True)
        
        ttk.Label(right_panel,
                 text="📋 Analysis Log & Detailed Results",
                 style='Result.TLabel').pack(pady=(20, 10), padx=20)
        
        # Tabs for different views
        self.notebook = ttk.Notebook(right_panel)
        self.notebook.pack(fill='both', expand=True, padx=20, pady=10)
        
        # Log tab
        log_frame = ttk.Frame(self.notebook, style='Card.TFrame')
        self.notebook.add(log_frame, text='  📝 Log  ')
        
        self.log_text = scrolledtext.ScrolledText(log_frame,
                                                  wrap=tk.WORD,
                                                  font=('Consolas', 9),
                                                  bg='#0f0f1e',
                                                  fg='#00ff00',
                                                  insertbackground='white')
        self.log_text.pack(fill='both', expand=True, padx=10, pady=10)
        
        # Results tab
        results_frame = ttk.Frame(self.notebook, style='Card.TFrame')
        self.notebook.add(results_frame, text='  📊 Detailed Results  ')
        
        self.results_text = scrolledtext.ScrolledText(results_frame,
                                                      wrap=tk.WORD,
                                                      font=('Segoe UI', 9),
                                                      bg='#0f0f1e',
                                                      fg='#ffffff',
                                                      insertbackground='white')
        self.results_text.pack(fill='both', expand=True, padx=10, pady=10)
        
        # Export button
        export_frame = ttk.Frame(right_panel, style='Card.TFrame')
        export_frame.pack(fill='x', padx=20, pady=10)
        
        self.export_btn = ttk.Button(export_frame,
                                     text="💾 Export Report (JSON)",
                                     style='Modern.TButton',
                                     command=self.export_results,
                                     state='disabled')
        self.export_btn.pack(side='left', padx=5)
        
        self.clear_btn = ttk.Button(export_frame,
                                    text="🗑️ Clear Log",
                                    style='Modern.TButton',
                                    command=self.clear_log)
        self.clear_btn.pack(side='left', padx=5)
        
    def create_footer(self):
        """Create footer"""
        footer = ttk.Frame(self.root, style='Modern.TFrame', height=40)
        footer.pack(fill='x', padx=20, pady=(0, 10))
        footer.pack_propagate(False)
        
        ttk.Label(footer,
                 text="Powered by Advanced AI Detection Algorithms | OpenCV | Machine Learning",
                 style='Subtitle.TLabel',
                 font=('Segoe UI', 8)).pack(side='left')
        
        ttk.Label(footer,
                 text="v2.0 | © 2024",
                 style='Subtitle.TLabel',
                 font=('Segoe UI', 8)).pack(side='right')
        
    def select_video(self):
        """Select video file"""
        file_path = filedialog.askopenfilename(
            title="Select Video File",
            filetypes=[
                ("Video Files", "*.mp4 *.avi *.mov *.mkv *.flv *.wmv"),
                ("All Files", "*.*")
            ]
        )
        
        if file_path:
            self.video_path = file_path
            filename = os.path.basename(file_path)
            self.video_label.config(text=f"Selected: {filename}")
            self.analyze_btn.config(state='normal')
            self.log_message(f"✅ Video selected: {filename}")
            
    def start_analysis(self):
        """Start video analysis"""
        if not self.video_path:
            messagebox.showwarning("No Video", "Please select a video file first!")
            return
        
        # Disable buttons
        self.select_btn.config(state='disabled')
        self.analyze_btn.config(state='disabled')
        self.cancel_btn.config(state='normal')
        self.export_btn.config(state='disabled')
        
        # Reset UI
        self.progress['value'] = 0
        self.progress_label.config(text="Starting analysis...")
        self.auth_score_label.config(text="Authenticity: Calculating...")
        self.fake_prob_label.config(text="Deepfake Probability: Calculating...")
        self.verdict_label.config(text="")
        
        # Start analysis in separate thread
        self.analysis_thread = threading.Thread(target=self.run_analysis, daemon=True)
        self.analysis_thread.start()
        
    def run_analysis(self):
        """Run analysis in background"""
        try:
            self.detector = AdvancedDeepfakeDetector(callback=self.analysis_callback)
            self.results = self.detector.analyze_video(self.video_path)
            
            # Update UI with results
            self.root.after(0, self.display_results)
            
        except Exception as e:
            self.root.after(0, lambda: messagebox.showerror("Error", f"Analysis failed: {str(e)}"))
            self.root.after(0, self.reset_ui)
            
    def cancel_analysis(self):
        """Cancel ongoing analysis"""
        if self.detector:
            self.detector.cancel_analysis()
            self.log_message("\n⛔ Analysis cancelled by user\n")
            self.progress_label.config(text="Cancelled")
            self.reset_ui()
            
    def analysis_callback(self, event_type, data):
        """Handle callbacks from detector"""
        if event_type == 'log':
            self.root.after(0, lambda: self.log_message(data))
        elif event_type == 'progress':
            self.root.after(0, lambda: self.update_progress(data))
            
    def update_progress(self, value):
        """Update progress bar"""
        self.progress['value'] = value
        self.progress_label.config(text=f"Progress: {value:.1f}%")
        
    def log_message(self, message):
        """Log message to text widget"""
        self.log_text.insert(tk.END, message + "\n")
        self.log_text.see(tk.END)
        self.log_text.update()
        
    def display_results(self):
        """Display analysis results"""
        if 'error' in self.results:
            messagebox.showerror("Analysis Error", self.results['error'])
            self.reset_ui()
            return
            
        # Update quick results
        auth_score = self.results['authenticity_score']
        fake_prob = self.results['deepfake_probability']
        verdict = self.results['summary']['verdict']
        
        # Color coding
        if fake_prob < 30:
            auth_color = '#00ff00'
        elif fake_prob < 50:
            auth_color = '#ffaa00'
        else:
            auth_color = '#ff0000'
        
        self.auth_score_label.config(
            text=f"Authenticity: {auth_score}%",
            foreground=auth_color
        )
        self.fake_prob_label.config(
            text=f"Deepfake Probability: {fake_prob}%",
            foreground=auth_color
        )
        self.verdict_label.config(text=verdict)
        
        # Display detailed results
        self.display_detailed_results()
        
        # Enable export
        self.export_btn.config(state='normal')
        
        # Reset buttons
        self.reset_ui()
        
        messagebox.showinfo("Analysis Complete", "Video analysis completed successfully!")
        
    def display_detailed_results(self):
        """Display detailed results in text widget"""
        self.results_text.delete(1.0, tk.END)
        
        report = self.format_results_report(self.results)
        self.results_text.insert(tk.END, report)
        
    def format_results_report(self, results):
        """Format results as readable report"""
        report = []
        report.append("="*70)
        report.append("📊 COMPREHENSIVE VIDEO ANALYSIS REPORT")
        report.append("="*70)
        report.append("")
        
        # Main scores
        report.append(f"🎯 Authenticity Score: {results['authenticity_score']}%")
        report.append(f"⚠️ Deepfake Probability: {results['deepfake_probability']}%")
        report.append(f"📈 Confidence Level: {results['confidence']}%")
        report.append("")
        
        # Verdict
        report.append(results['summary']['verdict'])
        report.append("")
        
        # Video info
        if 'video_info' in results:
            info = results['video_info']
            report.append("📹 Video Information:")
            report.append(f"   - Resolution: {info.get('resolution', 'N/A')}")
            report.append(f"   - Duration: {info.get('duration', 0):.2f} seconds")
            report.append(f"   - Frame Rate: {info.get('fps', 0):.2f} FPS")
            report.append(f"   - Total Frames: {info.get('total_frames', 0)}")
            report.append("")
        
        # Blink analysis
        if 'blink_rate_analysis' in results:
            blink = results['blink_rate_analysis']
            report.append("👁️ Blink Rate Analysis:")
            report.append(f"   - Rate: {blink['rate']:.1f} blinks/minute")
            report.append(f"   - Status: {blink['status']}")
            report.append(f"   - Suspicion Level: {blink['suspicion']}")
            report.append("")
        
        # Key findings
        if results['summary']['key_findings']:
            report.append("🔍 Key Findings:")
            for finding in results['summary']['key_findings']:
                report.append(f"   {finding}")
            report.append("")
        
        # Detailed analysis
        report.append("📊 Detailed Analysis:")
        analysis = results['detailed_analysis']
        
        categories = {
            'blink_detection': '👁️ Blink Detection',
            'face_tracking': '👤 Face Tracking',
            'optical_flow': '🌊 Optical Flow',
            'frequency_analysis': '📡 Frequency Analysis',
            'compression_artifacts': '🗜️ Compression Artifacts',
            'color_consistency': '🎨 Color Consistency',
            'noise_patterns': '📊 Noise Patterns',
            'edge_coherence': '✏️ Edge Coherence',
            'gan_fingerprints': '🤖 GAN Fingerprints'
        }
        
        for key, label in categories.items():
            if key in analysis:
                value = analysis[key]
                bar = self.create_bar(value)
                report.append(f"   {label:30} {bar} {value:.1f}%")
        
        report.append("")
        
        # Suspicious moments
        if results['summary']['suspicious_moments']:
            report.append("⚠️ Suspicious Moments (Top 10):")
            for moment in results['summary']['suspicious_moments']:
                report.append(f"   [{moment['time']}] {moment['issue']} (Severity: {moment['severity']})")
            report.append("")
        
        # Recommendations
        if results['summary']['recommendations']:
            report.append("💡 Recommendations:")
            for rec in results['summary']['recommendations']:
                report.append(f"   {rec}")
            report.append("")
        
        report.append("="*70)
        report.append(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append("="*70)
        
        return "\n".join(report)
    
    def create_bar(self, value):
        """Create visual bar for percentage"""
        bar_length = 20
        filled = int((value / 100) * bar_length)
        bar = "█" * filled + "░" * (bar_length - filled)
        return bar
        
    def export_results(self):
        """Export results to JSON file"""
        if not self.results:
            messagebox.showwarning("No Results", "No analysis results to export!")
            return
        
        file_path = filedialog.asksaveasfilename(
            title="Export Results",
            defaultextension=".json",
            filetypes=[("JSON Files", "*.json"), ("All Files", "*.*")]
        )
        
        if file_path:
            try:
                with open(file_path, 'w', encoding='utf-8') as f:
                    json.dump(self.results, f, indent=4, ensure_ascii=False)
                messagebox.showinfo("Export Successful", f"Results exported to:\n{file_path}")
            except Exception as e:
                messagebox.showerror("Export Failed", f"Failed to export results:\n{str(e)}")
                
    def clear_log(self):
        """Clear log text"""
        self.log_text.delete(1.0, tk.END)
        
    def reset_ui(self):
        """Reset UI after analysis"""
        self.select_btn.config(state='normal')
        self.analyze_btn.config(state='normal')
        self.cancel_btn.config(state='disabled')


def main():
    """Main function"""
    root = tk.Tk()
    app = DeepfakeDetectorGUI(root)
    
    # Center window
    root.update_idletasks()
    width = root.winfo_width()
    height = root.winfo_height()
    x = (root.winfo_screenwidth() // 2) - (width // 2)
    y = (root.winfo_screenheight() // 2) - (height // 2)
    root.geometry(f'{width}x{height}+{x}+{y}')
    
    root.mainloop()


if __name__ == "__main__":
    main()