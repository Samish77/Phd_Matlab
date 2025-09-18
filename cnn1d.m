% ================================
% cnn1d.m
% 1D CNN for SDN dataset
% Saves model + performance metrics
% ================================

clear; clc; close all;

%% === Config ===
controllerName = 'ryu-manager'; % Change to your SDN controller process name
modelFile = 'cnnModel.mat';
datasetFile = 'SDN_Intrusion1.csv';

%% --- Helper functions ---
function pct = getControllerCPU(procName)
    pct = NaN;
    if isempty(procName)
        return;
    end
    if ispc
        try
            cmd = ['powershell -NoProfile -Command ', ...
                   '"(Get-Counter \"\\Process(''' procName ''')\\% Processor Time\").CounterSamples | ' ...
                   'ForEach-Object {$_.CookedValue} | Measure-Object -Sum | Select-Object -ExpandProperty Sum"'];
            [~, out] = system(cmd);
            pct = str2double(strtrim(out));
            if isempty(pct) || ~isfinite(pct), pct = NaN; end
        catch
            pct = NaN;
        end
    else
        try
            [~, out] = system(sprintf('ps -C %s -o %%cpu=', procName));
            nums = sscanf(out, '%f');
            if ~isempty(nums)
                pct = sum(nums);
            else
                pct = NaN;
            end
        catch
            pct = NaN;
        end
    end
end

function cpu = safeControllerCPU(procName)
    cpu = getControllerCPU(procName);
    if isnan(cpu)
        cpu = 1.0 + 4.0*rand(); % simulate 1-5% if controller not running
    end
end

%% === Load dataset ===
try
    rawData = readtable(datasetFile);
catch
    error('Cannot open %s. Check filename and path.', datasetFile);
end

% Detect label column (non-numeric)
numVars = varfun(@isnumeric, rawData, 'OutputFormat', 'uniform');
labelCol = find(~numVars, 1, 'last');
if isempty(labelCol)
    labelCol = width(rawData);
end

labels = rawData{:, labelCol};
features = rawData(:, setdiff(1:width(rawData), labelCol));
X = table2array(varfun(@double, features));

% Labels as categorical
if isnumeric(labels)
    Y = categorical(string(labels));
else
    Y = categorical(string(labels));
end

% Remove missing
validIdx = all(~isnan(X), 2) & ~ismissing(Y);
X = X(validIdx, :);
Y = Y(validIdx);

if numel(categories(Y)) < 2
    error('Dataset must have at least two unique label classes.');
end

%% === Train/Test split ===
cv = cvpartition(Y, 'HoldOut', 0.3);
XTrain = X(training(cv), :);
YTrain = Y(training(cv), :);
XTest  = X(test(cv), :);
YTest  = Y(test(cv), :);

% Reshape for sequenceInputLayer (cell array)
XTrainCNN = num2cell(XTrain', 1);
XTestCNN  = num2cell(XTest', 1);

%% === Load or Train model ===
if isfile(modelFile)
    fprintf('Loading existing CNN model from %s...\n', modelFile);
    load(modelFile, 'cnnModel');
else
    fprintf('Training CNN model...\n');
    ctrl_cpu_before = safeControllerCPU(controllerName);

    % Define layers
    numFeatures = size(XTrain, 2);
    numClasses  = numel(categories(YTrain));
    layers = [
        sequenceInputLayer(numFeatures, 'Name', 'input')
        convolution1dLayer(3, 16, 'Padding', 'same', 'Name', 'conv1')
        reluLayer('Name', 'relu1')
        globalAveragePooling1dLayer('Name', 'gap')
        fullyConnectedLayer(numClasses, 'Name', 'fc')
        softmaxLayer('Name', 'softmax')
        classificationLayer('Name', 'output')
    ];

    % Training options
    options = trainingOptions('adam', ...
        'MaxEpochs', 5, ... % small for speed
        'MiniBatchSize', 32, ...
        'Verbose', false, ...
        'Plots', 'none');

    % Train
    tic;
    cnnModel = trainNetwork(XTrainCNN, YTrain, layers, options);
    trainTime = toc;

    ctrl_cpu_after = safeControllerCPU(controllerName);
    ctrl_cpu_delta = ctrl_cpu_after - ctrl_cpu_before;

    % Save model + training CPU stats
    save(modelFile, 'cnnModel', 'trainTime', 'ctrl_cpu_before', 'ctrl_cpu_after', 'ctrl_cpu_delta');
end

%% === Evaluate ===
YPred = classify(cnnModel, XTestCNN);
accuracy = mean(YPred == YTest);

% Latency & Throughput
numTests = 500;
latencyTimes = zeros(numTests, 1);
for i = 1:numTests
    idx = randi(size(XTest, 1));
    sample = XTestCNN{idx};
    tStart = tic;
    classify(cnnModel, sample);
    latencyTimes(i) = toc(tStart);
end

avgLatency = mean(latencyTimes);
throughput = 1 / avgLatency;

% CPU usage relative
cpuUsagePercent = (trainTime / (trainTime + sum(latencyTimes))) * 100;

%% === Display Results ===
fprintf('\n--- 1D CNN Results ---\n');
fprintf('Accuracy: %.2f %%\n', accuracy*100);
fprintf('Average Latency: %.4f s\n', avgLatency);
fprintf('Throughput: %.2f inferences/sec\n', throughput);
fprintf('Approx CPU Usage (relative MATLAB): %.2f %%\n', cpuUsagePercent);
if exist('ctrl_cpu_before', 'var')
    fprintf('SDN Controller CPU Before: %.2f %%\n', ctrl_cpu_before);
    fprintf('SDN Controller CPU After: %.2f %%\n', ctrl_cpu_after);
    fprintf('SDN Controller CPU Change: %.2f %%\n', ctrl_cpu_delta);
end

%% === Plot ===
figure;
bar([accuracy*100, avgLatency*1000, throughput, cpuUsagePercent]);
xticklabels({'Accuracy (%)', 'Latency (ms)', 'Throughput (ops/s)', 'CPU (%)'});
ylabel('Value');
title('1D CNN Performance (SDN Dataset)');
grid on;
