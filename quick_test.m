
clear; close all; clc;

%% Konfiguration
dataPath = 'audio_files';
maxFilesPerSpeaker = 100;  % Nur 100 Dateien pro Sprecher für schnellen Test

%% 1. Daten laden (begrenzt)
fprintf('Lade Audio-Daten (max %d pro Sprecher)...\n', maxFilesPerSpeaker);
[audioData, labels, speakerNames] = loadAudioData(dataPath);

if isempty(audioData)
    error('Keine Audio-Daten gefunden!');
end

% Begrenze auf maxFilesPerSpeaker pro Sprecher
limitedData = {};
limitedLabels = {};
counts = containers.Map(unique(labels), zeros(1, length(unique(labels))));

for i = 1:length(audioData)
    label = labels{i};
    if counts(label) < maxFilesPerSpeaker
        limitedData{end+1} = audioData{i};
        limitedLabels{end+1} = label;
        counts(label) = counts(label) + 1;
    end
end

audioData = limitedData;
labels = limitedLabels;

fprintf('Verwende %d Dateien von %d Sprechern\n', length(audioData), length(speakerNames));

%% 2. Spektrogramme erstellen
fprintf('Erstelle Spektrogramme...\n');
spectrograms = {};
labels_numeric = [];
uniqueSpeakers = unique(labels);
speakerMap = containers.Map(uniqueSpeakers, 1:length(uniqueSpeakers));

for i = 1:length(audioData)
    signal = audioData{i}.signal;
    fs = audioData{i}.fs;
    
    [S, ~, ~] = spectrogram(signal, 256, 128, 512, fs);
    S = abs(S).^2;
    S = 10*log10(S + eps);
    S = (S - min(S(:))) / (max(S(:)) - min(S(:)) + eps);
    S = imresize(S, [129, 128]);
    
    spectrograms{end+1} = S;
    labels_numeric(end+1) = speakerMap(labels{i});
    
    if mod(i, 50) == 0
        fprintf('Verarbeitet: %d/%d\n', i, length(audioData));
    end
end

%% 3. Daten aufteilen
fprintf('Teile Daten auf...\n');
n = length(spectrograms);
perm = randperm(n);
spectrograms = spectrograms(perm);
labels_numeric = labels_numeric(perm);

trainEnd = round(n * 0.7);
valEnd = trainEnd + round(n * 0.15);

trainData = spectrograms(1:trainEnd);
trainLabels = labels_numeric(1:trainEnd);
valData = spectrograms(trainEnd+1:valEnd);
valLabels = labels_numeric(trainEnd+1:valEnd);
testData = spectrograms(valEnd+1:end);
testLabels = labels_numeric(valEnd+1:end);

fprintf('Train: %d, Val: %d, Test: %d\n', length(trainLabels), length(valLabels), length(testLabels));

%% 4. Neural Network trainieren
fprintf('Trainiere Neural Network (schneller Test mit weniger Epochen)...\n');

inputSize = size(spectrograms{1});
trainArray = zeros([inputSize, 1, length(trainData)]);
for i = 1:length(trainData)
    trainArray(:, :, 1, i) = trainData{i};
end

valArray = zeros([inputSize, 1, length(valData)]);
for i = 1:length(valData)
    valArray(:, :, 1, i) = valData{i};
end

trainLabels_cat = categorical(trainLabels);
valLabels_cat = categorical(valLabels);

layers = [
    imageInputLayer([inputSize, 1])
    convolution2dLayer(3, 32, 'Padding', 'same')
    reluLayer
    maxPooling2dLayer(2, 'Stride', 2)
    convolution2dLayer(3, 64, 'Padding', 'same')
    reluLayer
    maxPooling2dLayer(2, 'Stride', 2)
    fullyConnectedLayer(128)
    reluLayer
    fullyConnectedLayer(length(speakerNames))
    softmaxLayer
    classificationLayer
];

options = trainingOptions('adam', ...
    'MaxEpochs', 10, ...  % Weniger Epochen für schnellen Test
    'MiniBatchSize', 32, ...
    'InitialLearnRate', 0.001, ...
    'ValidationData', {valArray, valLabels_cat}, ...
    'ValidationFrequency', 5, ...
    'Verbose', true, ...
    'Plots', 'training-progress');

net = trainNetwork(trainArray, trainLabels_cat, layers, options);

%% 5. Test
fprintf('Teste...\n');
testArray = zeros([inputSize, 1, length(testData)]);
for i = 1:length(testData)
    testArray(:, :, 1, i) = testData{i};
end

testPredictions = classify(net, testArray);
testAccuracy = sum(double(testPredictions) == testLabels) / length(testLabels) * 100;

fprintf('\n=== Ergebnis ===\n');
fprintf('Genauigkeit: %.2f%%\n', testAccuracy);

cm = confusionmat(testLabels, double(testPredictions));
figure;
confusionchart(cm, speakerNames);
title('Confusion Matrix - Schneller Test');

% Speichere Network
save('speaker_network.mat', 'net', 'speakerNames');
fprintf('\nFertig! Network gespeichert in speaker_network.mat\n');
fprintf('Du kannst jetzt test_single_audio.m verwenden um einzelne Dateien zu testen.\n');

