// Sources d'images : caméra, fichier vidéo, mire synthétique.
// Chacune expose `element` (affiché dans l'aperçu), `width`/`height`
// et `grab()` qui copie l'image courante dans un nouveau canvas.

function grabFrom(el, w, h) {
  const c = document.createElement('canvas');
  c.width = w; c.height = h;
  c.getContext('2d').drawImage(el, 0, 0, w, h);
  return c;
}

export class CameraSource {
  constructor(video) { this.video = video; this.element = video; this.label = 'Caméra'; }

  async start() {
    if (!navigator.mediaDevices?.getUserMedia) throw new Error('Caméra non disponible (HTTPS requis)');
    this.stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: {
        facingMode: { ideal: 'environment' },
        width: { ideal: 1920 },
        height: { ideal: 1080 },
      },
    });
    this.video.srcObject = this.stream;
    this.video.hidden = false;
    await this.video.play();
    await waitForSize(this.video);
    const s = this.stream.getVideoTracks()[0].getSettings();
    this.label = `Caméra ${this.video.videoWidth}×${this.video.videoHeight}${s.frameRate ? ' @' + Math.round(s.frameRate) + ' i/s' : ''}`;
  }

  get width() { return this.video.videoWidth; }
  get height() { return this.video.videoHeight; }
  grab() { return grabFrom(this.video, this.width, this.height); }

  stop() {
    this.stream?.getTracks().forEach((t) => t.stop());
    this.video.srcObject = null;
  }
}

export class VideoFileSource {
  constructor(video, file, playbackRate = 1) {
    this.video = video; this.file = file; this.element = video; this.rate = playbackRate;
    this.label = `Vidéo ${file.name}`;
  }

  async start() {
    this.url = URL.createObjectURL(this.file);
    this.video.srcObject = null;
    this.video.src = this.url;
    this.video.hidden = false;
    this.video.currentTime = 0;
    await waitForSize(this.video);
    this.video.playbackRate = this.rate;
    await this.video.play();
  }

  get ended() { return this.video.ended; }
  get width() { return this.video.videoWidth; }
  get height() { return this.video.videoHeight; }
  grab() { return grabFrom(this.video, this.width, this.height); }

  stop() {
    this.video.pause();
    this.video.removeAttribute('src');
    this.video.load();
    if (this.url) URL.revokeObjectURL(this.url);
  }
}

/** Mire animée : permet de tester toute la chaîne sans caméra. */
export class SyntheticFrameSource {
  constructor(canvas, video) {
    this.canvas = canvas; this.video = video; this.element = canvas;
    this.label = 'Mire synthétique 1280×720';
  }

  async start() {
    this.canvas.width = 1280; this.canvas.height = 720;
    this.canvas.hidden = false; this.video.hidden = true;
    const ctx = this.canvas.getContext('2d');
    const draw = (ts) => {
      const w = 1280, h = 720;
      ctx.fillStyle = '#5b7fa8'; ctx.fillRect(0, 0, w, h / 2);
      ctx.fillStyle = '#4a4f55'; ctx.fillRect(0, h / 2, w, h / 2);
      ctx.fillStyle = '#e9e9e9';
      const x = (ts / 8) % 160;
      for (let i = -1; i < 9; i++) ctx.fillRect(i * 160 + x, h * 0.75, 80, 10);
      ctx.fillStyle = '#fff'; ctx.font = 'bold 40px system-ui';
      ctx.fillText(new Date().toLocaleTimeString(), 40, 70);
      this.raf = requestAnimationFrame(draw);
    };
    this.raf = requestAnimationFrame(draw);
  }

  get width() { return 1280; }
  get height() { return 720; }
  grab() { return grabFrom(this.canvas, 1280, 720); }

  stop() {
    cancelAnimationFrame(this.raf);
    this.canvas.hidden = true; this.video.hidden = false;
  }
}

function waitForSize(video) {
  if (video.videoWidth > 0) return Promise.resolve();
  return new Promise((resolve, reject) => {
    const ok = () => { cleanup(); resolve(); };
    const ko = () => { cleanup(); reject(new Error('Vidéo illisible')); };
    const cleanup = () => { video.removeEventListener('loadedmetadata', ok); video.removeEventListener('error', ko); };
    video.addEventListener('loadedmetadata', ok);
    video.addEventListener('error', ko);
  });
}
