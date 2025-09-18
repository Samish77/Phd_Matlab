%% Unified Comparison Figure with Text Labels (Including Entropy-Based Hybrid)
clc; clear; close all;

% ================================
% Algorithms & Results
% ================================
algorithms   = {'Random Forest','LightGBM','1D CNN','Hybrid Model','Entropy Hybrid'};

% Accuracy (%)
accuracy     = [99.95, 99.83, 67.22, 99.75, 99.44];

% Latency (s)
latency      = [0.1065, 0.0444, 0.0014, 1e-7, 0.000001]; % entropy hybrid ~1e-6

% Throughput (inferences/sec)
throughput   = [9.39, 22.53, 708.60, 2023212.29, 2211071.91];

% MATLAB CPU Usage (%)
cpu_matlab   = [89.20, 92.45, 99.88, 100, 95.5]; % approximate for entropy hybrid

% Controller CPU delta (%)
cpu_delta    = [-0.35, -1.45, -1.95, 0.36, -3.62];

% ================================
% Create Figure
% ================================
figure('Name','SDN Model Performance Comparison','NumberTitle','off','Position',[100 100 1400 900]);

%% --- Subplot 1: Accuracy ---
subplot(2,2,1);
b = bar(categorical(algorithms), accuracy, 'FaceColor',[0.2 0.6 0.8]);
ylabel('Accuracy (%)'); title('Accuracy');
ylim([0 105]); grid on;

% Text labels
xtips = b.XEndPoints; ytips = b.YEndPoints;
text(xtips, ytips, string(round(accuracy,2))+"%",...
    'HorizontalAlignment','center','VerticalAlignment','bottom');

%% --- Subplot 2: Latency (log scale) ---
subplot(2,2,2);
b = bar(categorical(algorithms), latency, 'FaceColor',[0.8 0.4 0.2]);
ylabel('Latency (s)'); title('Latency (log scale)');
set(gca,'YScale','log'); grid on;

% Text labels
xtips = b.XEndPoints; ytips = b.YEndPoints;
labels = arrayfun(@(x) sprintf('%.2e',x), latency, 'UniformOutput', false);
text(xtips, ytips, labels,...
    'HorizontalAlignment','center','VerticalAlignment','bottom');

%% --- Subplot 3: Throughput (log scale) ---
subplot(2,2,3);
b = bar(categorical(algorithms), throughput, 'FaceColor',[0.4 0.7 0.4]);
ylabel('Throughput (inf/sec)'); title('Throughput (log scale)');
set(gca,'YScale','log'); grid on;

% Text labels
xtips = b.XEndPoints; ytips = b.YEndPoints;
labels = arrayfun(@(x) sprintf('%.2e',x), throughput, 'UniformOutput', false);
text(xtips, ytips, labels,...
    'HorizontalAlignment','center','VerticalAlignment','bottom');

%% --- Subplot 4: CPU Usage & Controller CPU Delta ---
subplot(2,2,4);
yyaxis left;
b1 = bar(categorical(algorithms), cpu_matlab, 0.4, 'FaceColor',[0.3 0.5 0.9]); hold on;
ylabel('MATLAB CPU Usage (%)');
ylim([80 105]); % zoom to highlight differences

% Text labels for MATLAB CPU
xtips = b1.XEndPoints; ytips = b1.YEndPoints;
text(xtips, ytips, string(round(cpu_matlab,2))+"%",...
    'HorizontalAlignment','center','VerticalAlignment','bottom','Color','b');

yyaxis right;
b2 = plot(categorical(algorithms), cpu_delta,'r--o','LineWidth',2,'MarkerFaceColor','r');
ylabel('Controller CPU Δ (%)');
ylim([-5 1]); % rescale to make small deltas visible
title('CPU Usage Comparison');
grid on;

% Text labels for CPU delta
for i = 1:length(cpu_delta)
    text(i, cpu_delta(i), sprintf('%.2f', cpu_delta(i)),...
        'HorizontalAlignment','center','VerticalAlignment','bottom','Color','r');
end

legend({'MATLAB CPU','Controller CPU Δ'}, 'Location','northoutside','Orientation','horizontal');

sgtitle('SDN Classification Models: Performance Comparison (Including Entropy-Based Hybrid)','FontWeight','bold','FontSize',14);
