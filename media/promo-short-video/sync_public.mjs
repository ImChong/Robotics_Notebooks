import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const OUT_DIR = path.join(HERE, 'out');
const REM_PUBLIC = path.join(HERE, 'remotion', 'public');
const REM_SRC = path.join(HERE, 'remotion', 'src');

fs.mkdirSync(path.join(REM_PUBLIC, 'captures'), { recursive: true });

fs.copyFileSync(path.join(OUT_DIR, 'timeline.json'), path.join(REM_SRC, 'timeline.json'));
fs.copyFileSync(path.join(OUT_DIR, 'master_audio.mp3'), path.join(REM_PUBLIC, 'master_audio.mp3'));

const capturesDir = path.join(OUT_DIR, 'captures');
for (const fname of fs.readdirSync(capturesDir)) {
  if (fname.endsWith('.png') || fname.endsWith('.mp4')) {
    fs.copyFileSync(path.join(capturesDir, fname), path.join(REM_PUBLIC, 'captures', fname));
  }
}

console.log('Synced timeline.json, master_audio.mp3, and captures into remotion/public & remotion/src.');
