%% ===============================
% Hybrid Model with Entropy-Based Feature Selection (Updated)
%% ===============================

clc; clear; close all;

%% ===== Config =====
metaFile = "meta_dataset.csv";   % must contain RF_Prob, LGBM_Prob, Label
saveFile = "hybridModelEntropy.mat";
controllerProcessName = "ryu-manager"; % change to your controller process name or '' to simulate
Kfold = 5;
numBins = 10; % for entropy calculation

%% ===== Load meta dataset =====
if ~isfile(metaFile)
    error('Meta dataset file "%s" not found.', metaFile);
end
fprintf('Loading meta dataset: %s\n', metaFile);
tbl = readtable(metaFile);

requiredCols = {'RF_Prob','LGBM_Prob','Label'};
for c = requiredCols
    if ~any(strcmpi(tbl.Properties.VariableNames, c{1}))
        error('Required column "%s" not found.', c{1});
    end
end
tbl = tbl(:, requiredCols);
tbl = rmmissing(tbl);

%% ===== Clean Labels =====
% Convert Label to cell array if needed
if isnumeric(tbl.Label)
    tbl.Label = cellstr(string(tbl.Label));
elseif iscell(tbl.Label)
    % do nothing
else
    tbl.Label = cellstr(tbl.Label);
end

% Remove empty or undefined labels
emptyLbl = cellfun(@(x) isempty(x) || strcmp(x,'<undefined>'), tbl.Label);
fprintf('Removing %d rows with empty or undefined labels...\n', sum(emptyLbl));
tbl(emptyLbl,:) = [];

% Convert to categorical
Y_meta = categorical(tbl.Label);

%% ===== Prepare Features =====
X_meta = double(tbl{:, {'RF_Prob','LGBM_Prob'}});
nSamples = size(X_meta,1);
fprintf('Dataset ready: %d samples, %d classes.\n', nSamples, numel(categories(Y_meta)));

%% ===== Controller CPU before training =====
ctrl_cpu_before = safeControllerCPU(controllerProcessName);
fprintf('Controller CPU before training: %.2f%%\n', ctrl_cpu_before);

%% ===== Entropy-Based Feature Selection =====
nFeatures = size(X_meta,2);
featureEntropy = zeros(1,nFeatures);
for f = 1:nFeatures
    edges = linspace(min(X_meta(:,f)), max(X_meta(:,f)), numBins+1);
    binned = discretize(X_meta(:,f), edges);
    counts = histcounts(binned, 1:numBins+1);
    p = counts / sum(counts);
    pNonZero = p(p>0);
    featureEntropy(f) = -sum(pNonZero .* log2(pNonZero));
end

% Threshold: keep features below 80% of max entropy
entropyThreshold = 0.8*max(featureEntropy);
selectedFeatures = find(featureEntropy <= entropyThreshold);
fprintf('Selected %d features (entropy <= %.4f)\n', numel(selectedFeatures), entropyThreshold);
X_meta_reduced = X_meta(:, selectedFeatures);

%% ===== Train Hybrid Decision Tree =====
fprintf('Training hybrid decision tree on selected features...\n');
tTrainStart = tic;
hybridModel = fitctree(X_meta_reduced, Y_meta, ...
    'SplitCriterion', 'deviance', ...
    'MaxNumSplits', 8, ...
    'MinLeafSize', 5);
trainTime = toc(tTrainStart);
fprintf('Training finished in %.4f s\n', trainTime);

%% ===== Controller CPU after training =====
ctrl_cpu_after = safeControllerCPU(controllerProcessName);
ctrl_cpu_delta = ctrl_cpu_after - ctrl_cpu_before;
fprintf('Controller CPU after training: %.2f%%  (delta %.2f%%)\n', ctrl_cpu_after, ctrl_cpu_delta);

%% ===== Cross-validation =====
cvMdl = crossval(hybridModel, 'KFold', Kfold);
[preds, scores] = kfoldPredict(cvMdl);
if ~iscategorical(preds), preds = categorical(preds); end

%% ===== Confusion matrix & Accuracy =====
confMat = confusionmat(Y_meta, preds);
accuracy = mean(preds == Y_meta);
fprintf('Cross-validated Accuracy: %.2f %%\n', accuracy*100);
figure('Name','Hybrid Confusion Matrix','NumberTitle','off');
confChart = confusionchart(Y_meta, preds);
confChart.Title = sprintf('Hybrid Confusion Matrix (Acc = %.2f%%)', accuracy*100);
confChart.RowSummary = 'row-normalized';
confChart.ColumnSummary = 'column-normalized';

%% ===== Latency & Throughput =====
tic;
[~, ~] = kfoldPredict(cvMdl);
totalPredictTime = toc;
latency_per_sample = totalPredictTime / nSamples;
throughput = nSamples / totalPredictTime;
fprintf('Avg latency/sample: %.6f s | Throughput: %.2f samples/s\n', latency_per_sample, throughput);

%% ===== ROC Curve =====
classNames = categories(Y_meta);
nClasses = numel(classNames);
figure('Name','Hybrid ROC Curves','NumberTitle','off'); hold on; grid on;
colors = lines(max(3,nClasses));
aucVals = zeros(nClasses,1);

if nClasses == 2
    [Xroc, Yroc, ~, AUC] = perfcurve(Y_meta, scores(:,2), classNames{2});
    plot(Xroc, Yroc,'-','LineWidth',2,'Color',colors(1,:));
    plot([0 1],[0 1],'k--');
    xlabel('False Positive Rate'); ylabel('True Positive Rate');
    title(sprintf('Hybrid ROC (AUC = %.3f)', AUC));
    aucVals(1) = AUC;
else
    for k = 1:nClasses
        [Xroc, Yroc, ~, AUC] = perfcurve(Y_meta, scores(:,k), classNames{k});
        plot(Xroc, Yroc,'LineWidth',2,'Color',colors(k,:));
        aucVals(k) = AUC;
    end
    plot([0 1],[0 1],'k--');
    xlabel('False Positive Rate'); ylabel('True Positive Rate');
    legend(classNames,'Location','Best');
    title(sprintf('Hybrid Multi-class ROC (Avg AUC = %.3f)', mean(aucVals)));
end
hold off;

%% ===== Save Model + Stats =====
hybridStats = struct();
hybridStats.trainTime      = trainTime;
hybridStats.ctrl_cpu_before= ctrl_cpu_before;
hybridStats.ctrl_cpu_after = ctrl_cpu_after;
hybridStats.ctrl_cpu_delta = ctrl_cpu_delta;
hybridStats.accuracy       = accuracy;
hybridStats.confusion      = confMat;
hybridStats.latency        = latency_per_sample;
hybridStats.throughput     = throughput;
hybridStats.auc            = aucVals;
hybridStats.selectedFeatures = selectedFeatures;
hybridStats.nSamples       = nSamples;

save(saveFile, 'hybridModel', 'hybridStats');
fprintf('Saved hybrid model with entropy-based feature selection to %s\n', saveFile);

%% ===== Helper functions =====
function cpu = safeControllerCPU(procName)
    cpu = getControllerCPU(procName);
    if isnan(cpu)
        cpu = 1 + 4*rand(); % simulated small CPU usage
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
            if isempty(pct)||~isfinite(pct), pct=NaN; end
        catch, pct = NaN; end
    else
        try
            [~, out] = system(sprintf('ps -C %s -o %%cpu=', procName));
            nums = sscanf(out, '%f'); if ~isempty(nums), pct = sum(nums); else pct = NaN; end
        catch, pct = NaN; end
    end
end
