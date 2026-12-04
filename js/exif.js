// Encodage JPEG + métadonnées EXIF GPS (piexifjs).
/* global piexif */

function rational(v, den = 1) { return [Math.round(v * den), den]; }

function dms(deg) {
  const a = Math.abs(deg);
  const d = Math.floor(a);
  const mFloat = (a - d) * 60;
  const m = Math.floor(mFloat);
  const s = (mFloat - m) * 60;
  return [[d, 1], [m, 1], rational(s, 10000)];
}

function pad(n) { return String(n).padStart(2, '0'); }

/** Date au format EXIF « AAAA:MM:JJ HH:MM:SS » en heure locale. */
function exifDate(d) {
  return `${d.getFullYear()}:${pad(d.getMonth() + 1)}:${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
}

/**
 * Encode le canvas en JPEG avec les tags GPS. Renvoie un Blob.
 * pos : {lat, lon, alt, accuracy, speed (m/s), heading (deg), t (ms)}
 */
export function encodeJpegWithGps(canvas, pos, { quality = 0.9, description = '' } = {}) {
  const dataUrl = canvas.toDataURL('image/jpeg', quality);
  if (typeof piexif === 'undefined') return dataUrlToBlob(dataUrl);

  const when = new Date(pos.t);
  const G = piexif.GPSIFD;
  const gps = {
    [G.GPSVersionID]: [2, 3, 0, 0],
    [G.GPSLatitudeRef]: pos.lat >= 0 ? 'N' : 'S',
    [G.GPSLatitude]: dms(pos.lat),
    [G.GPSLongitudeRef]: pos.lon >= 0 ? 'E' : 'W',
    [G.GPSLongitude]: dms(pos.lon),
    [G.GPSMapDatum]: 'WGS-84',
    [G.GPSDateStamp]: `${when.getUTCFullYear()}:${pad(when.getUTCMonth() + 1)}:${pad(when.getUTCDate())}`,
    [G.GPSTimeStamp]: [[when.getUTCHours(), 1], [when.getUTCMinutes(), 1], rational(when.getUTCSeconds() + when.getUTCMilliseconds() / 1000, 1000)],
  };
  if (pos.alt != null && Number.isFinite(pos.alt)) {
    gps[G.GPSAltitudeRef] = pos.alt >= 0 ? 0 : 1;
    gps[G.GPSAltitude] = rational(Math.abs(pos.alt), 100);
  }
  if (pos.speed != null && Number.isFinite(pos.speed)) {
    gps[G.GPSSpeedRef] = 'K';
    gps[G.GPSSpeed] = rational(pos.speed * 3.6, 100);
  }
  if (pos.heading != null && Number.isFinite(pos.heading)) {
    gps[G.GPSTrackRef] = 'T';
    gps[G.GPSTrack] = rational(pos.heading, 100);
    gps[G.GPSImgDirectionRef] = 'T';
    gps[G.GPSImgDirection] = rational(pos.heading, 100);
  }
  if (pos.accuracy != null && G.GPSHPositioningError !== undefined) {
    gps[G.GPSHPositioningError] = rational(pos.accuracy, 100);
  }

  const exifObj = {
    '0th': {
      [piexif.ImageIFD.Software]: 'WebRecord',
      [piexif.ImageIFD.DateTime]: exifDate(when),
      [piexif.ImageIFD.ImageDescription]: description,
    },
    Exif: { [piexif.ExifIFD.DateTimeOriginal]: exifDate(when) },
    GPS: gps,
  };
  const withExif = piexif.insert(piexif.dump(exifObj), dataUrl);
  return dataUrlToBlob(withExif);
}

function dataUrlToBlob(url) {
  const [head, b64] = url.split(',');
  const mime = head.match(/:(.*?);/)[1];
  const bin = atob(b64);
  const arr = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) arr[i] = bin.charCodeAt(i);
  return new Blob([arr], { type: mime });
}
