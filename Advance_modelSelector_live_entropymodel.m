%% Live SDN Model Monitoring & Comparative Analysis
clc; clear; close all;

%% ------------------------
% Configuration
%% ------------------------
algorithms   = {'Random Forest','LightGBM','1D CNN','Hybrid','Entropy-Hybrid'};
cpuThresholds = [30, 60, 90];       % CPU thresholds for model selection
updateInterval = 1;                 % seconds per iteration
totalTime = 60;                     % total simulation duration in seconds
numIterations = totalTime / updateInterval;

% Reference metrics (from experiments)
accuracy     = [99.95, 99.83, 67.22, 99.75, 99.44];
latency      = [0.1065, 0.0444, 0.0014, 1e-7, 1e-6];
throughput   = [9.39, 22.53, 708.6, 2023212.29, 2211071.91];

% Initialize logs
selectedIdxLog  = zeros(1,numIterations);
ctrlCpuLog      = zeros(1,numIterations);
latencyLog      = zeros(1,numIterations);
throughputLog   = zeros(1,numIterations);
packetTypeLog   = strings(1,numIterations);

%% ------------------------
% Initialize Live Figure
%% ------------------------
figure('Name','Live SDN Monitoring','NumberTitle','off','Position',[100 100 1400 700]);

subplot(2,2,1); hCPU = plot(NaN,NaN,'-o','LineWidth',1.5); grid on;
ylabel('Controller CPU (%)'); xlabel('Time (s)'); title('Controller CPU');

subplot(2,2,2); hModel = plot(NaN,NaN,'-s','LineWidth',1.5,'MarkerFaceColor','b'); grid on;
yticks(1:length(algorithms)); yticklabels(algorithms);
xlabel('Time (s)'); ylabel('Selected Model'); title('Model Selection');

subplot(2,2,3); hLat = plot(NaN,NaN,'-d','LineWidth',1.5,'MarkerFaceColor','r'); grid on;
xlabel('Time (s)'); ylabel('Latency (s)'); title('Latency');

subplot(2,2,4); hTP = plot(NaN,NaN,'-^','LineWidth',1.5,'MarkerFaceColor','g'); grid on;
xlabel('Time (s)'); ylabel('Throughput (inf/sec)'); title('Throughput');

sgtitle('Live SDN Model Selection & Performance','FontWeight','bold','FontSize',14);

%% ------------------------
% Simulation Loop
%% ------------------------
timeVec = (1:numIterations)*updateInterval;
for t = 1:numIterations
    % --- 1. Measure controller CPU ---
    ctrlCpu = safeControllerCPU('ryu-manager');
    if isnan(ctrlCpu), ctrlCpu = 10 + 5*rand(); end
    ctrlCpuLog(t) = ctrlCpu;

    % --- 2. Simulate packet type ---
    pktTypeRand = rand();
    if pktTypeRand < 0.7
        pktType = 'Normal';
    elseif pktTypeRand < 0.85
        pktType = 'DDoS';
    else
        pktType = 'PortScan';
    end
    packetTypeLog(t) = pktType;

    % --- 3. Select model ---
    if ctrlCpu < cpuThresholds(1)
        selectedIdx = 5; % Entropy-Hybrid
    elseif ctrlCpu < cpuThresholds(2)
        selectedIdx = 4; % Hybrid
    elseif ctrlCpu < cpuThresholds(3)
        selectedIdx = 2; % LightGBM
    else
        selectedIdx = 3; % 1D CNN
    end
    selectedIdxLog(t) = selectedIdx;

    % --- 4. Latency & Throughput ---
    latencyLog(t) = latency(selectedIdx);
    throughputLog(t) = throughput(selectedIdx);

    % --- 5. Update Live Plots ---
    % Controller CPU
    subplot(2,2,1);
    set(hCPU,'XData',timeVec(1:t),'YData',ctrlCpuLog(1:t));

    % Model Selection
    subplot(2,2,2);
    set(hModel,'XData',timeVec(1:t),'YData',selectedIdxLog(1:t));

    % Latency
    subplot(2,2,3);
    set(hLat,'XData',timeVec(1:t),'YData',latencyLog(1:t));

    % Throughput
    subplot(2,2,4);
    set(hTP,'XData',timeVec(1:t),'YData',throughputLog(1:t));

    drawnow;
    pause(updateInterval);
end

%% ------------------------
% Summary Comparative Graphs
%% ------------------------
figure('Name','SDN Model Comparative Summary','NumberTitle','off','Position',[100 100 1200 700]);

% Average CPU per model
avgCpuPerModel = zeros(1,length(algorithms));
for i = 1:length(algorithms)
    avgCpuPerModel(i) = mean(ctrlCpuLog(selectedIdxLog==i));
end

% Average Latency & Throughput per model
avgLatencyPerModel = zeros(1,length(algorithms));
avgThroughputPerModel = zeros(1,length(algorithms));
for i = 1:length(algorithms)
    idxs = find(selectedIdxLog==i);
    if ~isempty(idxs)
        avgLatencyPerModel(i) = mean(latencyLog(idxs));
        avgThroughputPerModel(i) = mean(throughputLog(idxs));
    end
end

% 1. CPU
subplot(2,2,1);
bar(avgCpuPerModel,'FaceColor',[0.3 0.5 0.9]);
ylabel('Controller CPU (%)'); xticks(1:length(algorithms)); xticklabels(algorithms);
title('Average Controller CPU per Model'); grid on;

% 2. Model Selection Frequency
subplot(2,2,2);
bar(histcounts(selectedIdxLog,1:length(algorithms)+1),'FaceColor',[0.8 0.4 0.2]);
ylabel('Selections'); xticks(1:length(algorithms)); xticklabels(algorithms);
title('Model Selection Frequency'); grid on;

% 3. Latency
subplot(2,2,3);
bar(avgLatencyPerModel,'FaceColor',[0.9 0.6 0.2]);
ylabel('Latency (s)'); xticks(1:length(algorithms)); xticklabels(algorithms);
title('Average Latency per Model'); grid on;

% 4. Throughput
subplot(2,2,4);
bar(avgThroughputPerModel,'FaceColor',[0.4 0.7 0.4]);
ylabel('Throughput (inf/sec)'); xticks(1:length(algorithms)); xticklabels(algorithms);
title('Average Throughput per Model'); grid on;

sgtitle('SDN Models: Comparative Performance Summary','FontWeight','bold','FontSize',14);

%% ------------------------
% Helper Functions
%% ------------------------
function cpu = safeControllerCPU(procName)
    cpu = getControllerCPU(procName);
    if isnan(cpu)
        cpu = 5 + 5*rand(); % fallback simulation
    end
end

function pct = getControllerCPU(procName)
    pct = NaN;
    if isempty(procName), return; end
    if ispc
        try
            cmd = ['powershell -NoProfile -Command ', ...
                '"(Get-Counter \"\\Process(''' procName ''')\\% Processor Time\").CounterSamples | ForEach-Object {$_.CookedValue} | Measure-Object -Sum | Select-Object -ExpandProperty Sum"'];
            [~, out] = system(cmd); pct = str2double(strtrim(out));
        catch, pct = NaN; end
    else
        try
            [~, out] = system(sprintf('ps -C %s -o %%cpu=', procName));
            nums = sscanf(out, '%f'); if ~isempty(nums), pct = sum(nums); else pct = NaN; end
        catch, pct = NaN; end
    end
end

