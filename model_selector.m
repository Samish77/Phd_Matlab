%% Real-Time Adaptive Model Selector for SDN
clc; clear; close all;

% Simulation Parameters
monitorTime = 60;      % total monitoring time (sec)
interval    = 5;       % check every 5 seconds
timeSteps   = monitorTime / interval;

% Store decision logs
decisionLog = cell(timeSteps, 2);

fprintf('--- Real-Time Adaptive Model Selector ---\n');

for t = 1:timeSteps
    % ===== Step 1: Get Current CPU Load =====
    % (Replace with real CPU reading if available)
    % Example: cpuLoad = randi([5 95]);  % simulate random load %
    
    % On Windows, we can use:  [~, sys] = memory; cpuLoad = sys.PhysicalMemory.Load; 
    % Here I simulate for demo:
    cpuLoad = randi([5 95]); 
    
    % ===== Step 2: Select Algorithm =====
    chosenModel = selectAlgorithm(cpuLoad);  % call function
    
    % ===== Step 3: Log result =====
    decisionLog{t,1} = sprintf('t = %ds', t*interval);
    decisionLog{t,2} = sprintf('CPU = %d%% → %s', cpuLoad, chosenModel);
    
    % ===== Step 4: Wait for next cycle =====
    pause(interval);
end

% ===== Step 5: Show log =====
fprintf('\n--- Decision Log ---\n');
for i = 1:timeSteps
    fprintf('%s | %s\n', decisionLog{i,1}, decisionLog{i,2});
end

%% Supporting Function
function chosenModel = selectAlgorithm(cpuLoad)
    % Thresholds (adjust experimentally)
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

    fprintf('CPU Load = %.2f%% → Selected: %s\n', cpuLoad, chosenModel);
end
