// BankNoteAI portal browser helpers: camera capture and file download.
window.bankNoteCamera = {
  stream: null,
  async start(videoId) {
    try {
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        return 'Camera API is not available in this browser.';
      }
      const streamPromise = navigator.mediaDevices.getUserMedia({
        video: { facingMode: 'environment' },
        audio: false,
      });
      const timeoutPromise = new Promise((_, reject) =>
        setTimeout(() => reject(new Error('timed out waiting for camera permission')), 10000),
      );
      this.stream = await Promise.race([streamPromise, timeoutPromise]);
      const video = document.getElementById(videoId);
      if (!video) {
        this.stop();
        return 'Video element not found.';
      }
      video.srcObject = this.stream;
      await video.play();
      return '';
    } catch (e) {
      return 'Camera unavailable: ' + (e && e.message ? e.message : e);
    }
  },
  stop() {
    if (this.stream) {
      this.stream.getTracks().forEach((t) => t.stop());
      this.stream = null;
    }
    const video = document.getElementById('camera-video');
    if (video) video.srcObject = null;
  },
  capture(videoId) {
    const video = document.getElementById(videoId);
    if (!video || !this.stream) return null;
    const canvas = document.createElement('canvas');
    canvas.width = video.videoWidth || 640;
    canvas.height = video.videoHeight || 480;
    canvas.getContext('2d').drawImage(video, 0, 0);
    return canvas.toDataURL('image/png');
  },
};

window.bankNoteFiles = {
  downloadText(filename, text) {
    const blob = new Blob([text], { type: 'text/csv;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  },
};
