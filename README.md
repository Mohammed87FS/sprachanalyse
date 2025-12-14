# Aufgabe 18: Spracherkennung mit Neural Networks

Einfache MATLAB-Implementierung für Spracherkennung.

## Verwendung

1. Audio-Dateien im Ordner `audio_files` ablegen (Struktur: `audio_files/Sprecher_Name/audio.wav`)
2. In MATLAB ausführen:
   ```matlab
   speaker_recognition_main
   ```

## Dateien

- `speaker_recognition_main.m` - Hauptskript
- `loadAudioData.m` - Lädt Audio-Dateien

## Was passiert

1. Lädt alle WAV-Dateien aus `audio_files`
2. Erstellt Spektrogramme
3. Teilt Daten in Train/Val/Test (70/15/15)
4. Trainiert einfaches CNN
5. Zeigt Genauigkeit und Confusion Matrix

## Anforderungen

- MATLAB mit Deep Learning Toolbox
- Audio-Dateien im Ordner `audio_files`
