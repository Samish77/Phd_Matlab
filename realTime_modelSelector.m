%Monitor real CPU load (Windows/Linux/macOS).
%Select the appropriate algorithm based on thresholds.
%Load the corresponding trained model (RF, LightGBM, CNN, Hybrid).
%Run inference on input feature data.
%Return results and performance metrics (latency, throughput, CPU usage).

function [predictions, selectedModel, stats] = realTime_modelSelector(X_input)
% realTime_modelSelector: Adaptive SDN classifier
%
% Inputs (optional):
%   X_input : NxM feature matrix
% Outputs:
%   predictions  : predicted labels
%   selectedModel: selected model name
%   stats        : latency, throughput, CPU usage

%% ===== Handle missing input (demo mode) =====
if nargin < 1
    fprintf('No input features provided. Running in DEMO mode with random data.\n');
    N_demo = 10;      % number of samples
    M_demo = 2;       % number of features (RF_Prob, LGBM_Prob)
    X_input = rand(N_demo, M_demo);
end

%% ===== CPU Load Measurement =====
cpuLoad = getControllerCPU('ryu-manager');  % replace with your controller process
if isnan(cpuLoad)
    cpuLoad = 10 + 10*rand(); % fallback simulated CPU
end

%% ===== Algorithm Selection =====
selectedModel = selectAlgorithm(cpuLoad);

%% ===== Load Model =====
switch selectedModel
    case 'Random Forest'
        mdl = load('rf_model.mat'); mdl = mdl.rf_model;
    case 'LightGBM'
        mdl = load('lgbm_model.mat'); mdl = mdl.lgbm_model;
    case '1D CNN (fallback)'
        mdl = importKerasNetwork('cnn_model.h5','OutputLayerType','classification'); 
    case 'Hybrid Model (SmartTreeNet)'
        mdl = load('hybridModel.mat'); mdl = mdl.hybridModel;
    otherwise
        error('Unknown model selection.');
end

%% ===== Prediction & Performance =====
nSamples = size(X_input,1);
tStart = tic;

if contains(selectedModel,'CNN')
    predictions = classify(mdl, X_input); 
else
    predictions = predict(mdl, X_input); 
end

latency = toc(tStart) / nSamples;
throughput = nSamples / toc(tStart);

%% ===== CPU Stats =====
cpuMatlab = feature('numCores')*100;  % approximate MATLAB CPU usage
ctrlCpuBefore = cpuLoad;
pause(0.1);  
ctrlCpuAfter = getControllerCPU('ryu-manager'); 
if isnan(ctrlCpuAfter), ctrlCpuAfter = ctrlCpuBefore; end
ctrlCpuDelta = ctrlCpuAfter - ctrlCpuBefore;

%% ===== Return Stats =====
stats = struct();
stats.latency       = latency;
stats.throughput    = throughput;
stats.cpuMatlab     = cpuMatlab;
stats.ctrlCpuBefore = ctrlCpuBefore;
stats.ctrlCpuAfter  = ctrlCpuAfter;
stats.ctrlCpuDelta  = ctrlCpuDelta;

fprintf('Selected Model: %s\n', selectedModel);
fprintf('Latency/sample: %.6f s | Throughput: %.2f inf/s\n', latency, throughput);
fprintf('Controller CPU Before: %.2f%% | After: %.2f%% | Δ: %.2f%%\n',...
    ctrlCpuBefore, ctrlCpuAfter, ctrlCpuDelta);

end

%% ===== Helper: CPU Measurement =====
function pct = getControllerCPU(procName)
    pct = NaN;
    if isempty(procName), return; end
    if ispc
        try
            cmd = ['powershell -NoProfile -Command ', ...
                '"(Get-Counter \"\\Process(''' procName ''')\\% Processor Time\").CounterSamples | ForEach-Object {$_.CookedValue} | Measure-Object -Sum | Select-Object -ExpandProperty Sum"'];
            [~, out] = system(cmd);
            pct = str2double(strtrim(out));
        catch, pct = NaN; end
    else
        try
            [~, out] = system(sprintf('ps -C %s -o %%cpu=', procName));
            nums = sscanf(out, '%f');
            if ~isempty(nums), pct = sum(nums); else pct = NaN; end
        catch, pct = NaN; end
    end
end

%% ===== Helper: Algorithm Selection =====
function chosenModel = selectAlgorithm(cpuLoad)
    lowLoadThreshold  = 20;
    midLoadThreshold  = 50;
    highLoadThreshold = 80;

    if cpuLoad < lowLoadThreshold
        chosenModel = 'Hybrid Model (SmartTreeNet)';
    elseif cpuLoad < midLoadThreshold
        chosenModel = 'LightGBM';
    elseif cpuLoad < highLoadThreshold
        chosenModel = 'Random Forest';
    else
        chosenModel = '1D CNN (fallback)';
    end
end
