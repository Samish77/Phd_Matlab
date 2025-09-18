%% Real-Time CPU Monitoring and Adaptive Model Selection
clc; clear; close all;

% ------------------------
% Configuration
% ------------------------
controllerProcess = 'ryu-manager'; % SDN controller process
monitorTime       = 60;            % total monitoring time in seconds
interval          = 2;             % seconds per update
nIter             = floor(monitorTime/interval);

% Preallocate logs
cpuLog      = zeros(nIter,1);
modelLog    = strings(nIter,1);
latencyLog  = zeros(nIter,1);
throughputLog = zeros(nIter,1);

% Map model names to numeric IDs for plotting
modelMap = containers.Map({'Hybrid Model (SmartTreeNet)','LightGBM','Random Forest','1D CNN (fallback)'},1:4);

% Prepare live figure
figure('Name','Real-Time CPU & Model Selection','NumberTitle','off');
subplot(4,1,1); hCPU = plot(NaN,NaN,'-o'); title('Controller CPU %'); xlabel('Iteration'); ylabel('CPU %'); grid on; hold on;
subplot(4,1,2); hModel = plot(NaN,NaN,'-s'); title('Selected Model'); xlabel('Iteration'); ylabel('Model'); grid on; hold on;
yticks([1 2 3 4]); yticklabels({'Hybrid','LightGBM','RF','CNN'});
subplot(4,1,3); hLatency = plot(NaN,NaN,'-d'); title('Latency per Sample (s)'); xlabel('Iteration'); ylabel('Latency'); grid on; hold on;
subplot(4,1,4); hThroughput = plot(NaN,NaN,'-^'); title('Throughput (samples/s)'); xlabel('Iteration'); ylabel('Throughput'); grid on; hold on;

% ------------------------
% Monitoring loop
% ------------------------
for iter = 1:nIter
    % --- Generate demo traffic features ---
    N_demo = 10; M_demo = 2;
    X_input = rand(N_demo,M_demo);

    % --- Run adaptive selector ---
    [preds, selectedModel, stats] = realTime_modelSelector(X_input);

    % --- Log stats ---
    cpuLog(iter)       = stats.ctrlCpuBefore;
    modelLog(iter)     = selectedModel;
    latencyLog(iter)   = stats.latency;
    throughputLog(iter)= stats.throughput;

    % --- Update plots ---
    subplot(4,1,1); set(hCPU,'XData',1:iter,'YData',cpuLog(1:iter));
    subplot(4,1,2); set(hModel,'XData',1:iter,'YData',cell2mat(values(modelMap,cellstr(modelLog(1:iter)))));
    subplot(4,1,3); set(hLatency,'XData',1:iter,'YData',latencyLog(1:iter));
    subplot(4,1,4); set(hThroughput,'XData',1:iter,'YData',throughputLog(1:iter));
    drawnow;

    pause(interval);
end

