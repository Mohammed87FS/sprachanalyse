%% Einfacher Test für einzelne Audio-Datei
close all; clc;

%% Pfad zur Test-Audio-Datei
% Ändere diesen Pfad zu einer Audio-Datei aus deinem Dataset
testAudioPath = 'audio_files\Jens_Stoltenberg\1.wav';

%% Lade Network
if exist('speaker_network.mat', 'file')
    fprintf('Lade Network...\n');
    load('speaker_network.mat', 'net', 'speakerNames');
elseif exist('net', 'var') && exist('speakerNames', 'var')
    fprintf('Verwende Network aus Workspace...\n');
else
    error('Network nicht gefunden! Bitte zuerst speaker_recognition_main.m oder quick_test.m ausführen!');
end

%% Lade und verarbeite Audio
fprintf('Lade Audio: %s\n', testAudioPath);

if ~exist(testAudioPath, 'file')
    fprintf('Datei nicht gefunden! Bitte Pfad anpassen.\n');
    return;
end

[audio, fs] = audioread(testAudioPath);

% Mono
if size(audio, 2) > 1
    audio = mean(audio, 2);
end

% Normalisiere
if max(abs(audio)) > 0
    audio = audio / max(abs(audio));
end

%% Erstelle Spektrogramm
fprintf('Erstelle Spektrogramm...\n');
[S, ~, ~] = spectrogram(audio, 256, 128, 512, fs);
S = abs(S).^2;
S = 10*log10(S + eps);
S = (S - min(S(:))) / (max(S(:)) - min(S(:)) + eps);
S = imresize(S, [129, 128]);

%% Klassifiziere
fprintf('Klassifiziere...\n');
inputArray = zeros([size(S), 1, 1]);
inputArray(:, :, 1, 1) = S;

prediction = classify(net, inputArray);
scores = predict(net, inputArray);
confidence = max(scores) * 100;

%% Zeige Ergebnis
fprintf('\n=== Ergebnis ===\n');
fprintf('Vorhergesagter Sprecher: %s\n', speakerNames{double(prediction)});
fprintf('Konfidenz: %.2f%%\n', confidence);
fprintf('\nAlle Wahrscheinlichkeiten:\n');
for i = 1:length(speakerNames)
    fprintf('  %s: %.2f%%\n', speakerNames{i}, scores(i) * 100);
end

