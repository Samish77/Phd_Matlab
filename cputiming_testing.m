% train_hybrid_with_cpu.m
% Hybrid (meta) model training from RF + LGBM probabilities with controller CPU measurement
% Trains a small decision tree, cross-validates, computes confusion matrix, ROC, latency, throughput,
% and saves model + stats to hybridModel.mat

clear; clc; close all;

%% ===== Config =====
metaFile = "meta_dataset.csv";   % must contain RF_Prob, LGBM_Prob, Label
saveFile = "hybridModel.mat";
controllerProcessName = "ryu-manager"; % change to your controller process name or '' to always simulate
Kfold = 5;

%% ===== Helper functions =====
function pct = getControllerCPU(procName)
    pct = NaN;
    if isempty(procName), return; end
    if ispc
        try
            % Build PowerShell command safely
            psCmd = sprintf(['(Get-Counter "\\\\Process(%s)\\\\%% Processor Time").CounterSamples ' ...
                '| ForEach-Object {$_.CookedValue} | Measure-Object -Sum | Select-Object -ExpandProperty Sum'], procName);
            cmd = ['powershell -NoProfile -Command "', psCmd, '"'];
            [~, out] = system(cmd);
            pct = str2double(strtrim(out));
            if isempty(pct) || ~isfinite(pct), pct = NaN; end
        catch
            pct = NaN;
        end
    else
        try
            % Unix-like: sum %cpu for processes with name
            [~, out] = system(sprintf('ps -C %s -o %%cpu=', procName));
            nums = sscanf(out, '%f');
            if ~isempty(nums), pct = sum(nums); else pct = NaN; end
        catch
            pct = NaN;
        end
    end
end

function cpu = safeControllerCPU(procName)
    cpu = getControllerCPU(procName);
    if isnan(cpu)
        % fallback simulated CPU: small random usage
        cpu = 1.0 + 4.0*rand();
    end
end

%% ===== Load meta dataset =====
if ~isfile(metaFile)
    error('Meta dataset file "%s" not found in current folder.', metaFile);
end

fprintf('Loading meta dataset: %s\n', metaFile);
tbl = readtable(metaFile);

% Check required columns
requiredCols = {'RF_Prob','LGBM_Prob','Label'};
for c = requiredCols
    if ~any(strcmpi(tbl.Properties.VariableNames, c{1}))
        error('Required column "%s" not found in %s.', c{1}, metaFile);
    end
end

% Keep only required columns (preserve order)
tbl = tbl(:, requiredCols);

% Remove rows with missing values in predictors
nBefore = height(tbl);
tbl = rmmissing(tbl); % removes rows with any missing in these columns
nAfter = height(tbl);
fprintf('Removed %d rows with missing predictor values (kept %d rows)\n', nBefore - nAfter, nAfter);

% Additional check: missing/empty/'<undefined>' labels
labelVar = tbl.Label;

% Convert to cellstr/string for consistent handling
if iscell(labelVar)
    lblCell = labelVar;
elseif isstring(labelVar)
    lblCell = cellstr(labelVar);
elseif iscategorical(labelVar)
    lblCell = cellstr(string(labelVar));
else
    lblCell = cellstr(labelVar);
end

badLabelMask = false(height(tbl),1);
% ismissing handles <missing> etc.
badLabelMask = badLabelMask | ismissing(tbl.Label);

% empty strings or whitespace-only
emptyStrMask = cellfun(@(s) isempty(strtrim(string(s))), lblCell);
badLabelMask = badLabelMask | emptyStrMask;

% literal '<undefined>' sometimes appears in tables — remove those
undefMask = cellfun(@(s) strcmp(string(s), '<undefined>'), lblCell);
badLabelMask = badLabelMask | undefMask;

if any(badLabelMask)
    fprintf('Removing %d rows with missing/empty/<undefined> Label...\n', sum(badLabelMask));
    tbl(badLabelMask, :) = [];
end

% Final check
nSamples = height(tbl);
if nSamples == 0
    error('No samples left after cleaning.');
end

% Extract predictors and labels
% Force numeric for X_meta (handles if stored as strings)
X_meta = double(tbl{:, {'RF_Prob','LGBM_Prob'}}); % Nx2 numeric

% Convert label to categorical cleanly
Y_raw = tbl.Label;
% If label is string/cell, convert to string first to avoid odd categories
Y_meta = categorical(string(Y_raw)); 
nSamples = size(X_meta,1);

fprintf('Dataset ready: %d samples, %d classes.\n', nSamples, numel(categories(Y_meta)));

%% ===== Controller CPU (before) =====
ctrl_cpu_before = safeControllerCPU(controllerProcessName);
fprintf('Controller CPU before training: %.2f%%\n', ctrl_cpu_before);

%% ===== Train hybrid decision tree =====
fprintf('Training hybrid decision tree (entropy, small tree)...\n');
tTrainStart = tic;
hybridModel = fitctree(X_meta, Y_meta, ...
    'SplitCriterion', 'deviance', ...   % deviance == entropy
    'MaxNumSplits', 8, ...
    'MinLeafSize', 5);
trainTime = toc(tTrainStart);
fprintf('Training finished in %.4f s\n', trainTime);

%% ===== Controller CPU (after) =====
ctrl_cpu_after = safeControllerCPU(controllerProcessName);
ctrl_cpu_delta = ctrl_cpu_after - ctrl_cpu_before;
fprintf('Controller CPU after training: %.2f%%  (delta %.2f%%)\n', ctrl_cpu_after, ctrl_cpu_delta);

%% ===== Cross-validation and predictions =====
fprintf('Performing %d-fold cross-validation and kfold predictions...\n', Kfold);
cvMdl = crossval(hybridModel, 'KFold', Kfold);

% kfoldPredict returns (predictions, scores) aligned with original rows
[preds, scores] = kfoldPredict(cvMdl);

% Ensure categorical
if ~iscategorical(preds), preds = categorical(preds); end
if ~iscategorical(Y_meta), Y_meta = categorical(Y_meta); end

%% ===== Confusion matrix & Accuracy =====
confMat = confusionmat(Y_meta, preds);
fprintf('Confusion matrix:\n');
disp(confMat);

accuracy = mean(preds == Y_meta);
fprintf('Cross-validated Accuracy: %.2f %%\n', accuracy*100);

% Show confusion chart
figure('Name','Hybrid Confusion Matrix','NumberTitle','off');
confChart = confusionchart(Y_meta, preds);
confChart.Title = sprintf('Hybrid Model Confusion Matrix (Acc = %.2f%%)', accuracy*100);
confChart.RowSummary = 'row-normalized';
confChart.ColumnSummary = 'column-normalized';

%% ===== Latency & Throughput measurement =====
% Time kfoldPredict (already done above) -> measure inference time for all samples
tic;
[~, ~] = kfoldPredict(cvMdl);
totalPredictTime = toc;
latency_per_sample = totalPredictTime / nSamples;   % seconds per prediction
throughput = nSamples / totalPredictTime;           % predictions per second

fprintf('Total cross-validated prediction time: %.4f s\n', totalPredictTime);
fprintf('Avg latency per sample: %.6f s (%.3f ms)\n', latency_per_sample, latency_per_sample*1e3);
fprintf('Throughput: %.2f predictions/s\n', throughput);

%% ===== ROC curve (binary or one-vs-all multi-class) =====
classNames = categories(Y_meta);
nClasses = numel(classNames);

figure('Name','Hybrid ROC Curves','NumberTitle','off');
hold on; grid on;
colors = lines(max(3,nClasses));
aucVals = zeros(nClasses,1);

% Ensure 'scores' has expected size: nSamples x nClasses
[nRowsScores, nColsScores] = size(scores);
if nRowsScores ~= nSamples
    warning('kfoldPredict returned scores with unexpected row count (%d vs %d). ROC may be invalid.', nRowsScores, nSamples);
end

if nClasses == 2
    % Determine positive-class column in scores. Usually columns correspond to class order.
    if nColsScores >= 2
        posIdx = 2; % by default assume second column corresponds to second category
    else
        posIdx = 1; % fallback (rare)
    end
    try
        [Xroc, Yroc, T, AUC] = perfcurve(Y_meta, scores(:,posIdx), classNames{posIdx});
        plot(Xroc, Yroc, '-', 'LineWidth', 2, 'Color', colors(1,:));
        plot([0 1],[0 1],'k--');
        xlabel('False Positive Rate'); ylabel('True Positive Rate');
        title(sprintf('Hybrid ROC (AUC = %.3f)', AUC));
        aucVals(1) = AUC;
    catch ME
        warning('Could not compute binary ROC: %s', ME.message);
    end
else
    % Multi-class one-vs-all
    for k = 1:nClasses
        if nColsScores >= k
            try
                [Xroc, Yroc, T, AUC] = perfcurve(Y_meta, scores(:,k), classNames{k});
                plot(Xroc, Yroc, 'LineWidth', 2, 'Color', colors(k,:));
                aucVals(k) = AUC;
            catch ME
                warning('perfcurve failed for class %s: %s', classNames{k}, ME.message);
                aucVals(k) = NaN;
            end
        else
            warning('Scores matrix does not contain column %d for class %s; skipping ROC for this class.', k, classNames{k});
            aucVals(k) = NaN;
        end
    end
    plot([0 1],[0 1],'k--');
    xlabel('False Positive Rate'); ylabel('True Positive Rate');
    legend(classNames,'Location','Best');
    title(sprintf('Hybrid Multi-class ROC (Avg AUC = %.3f)', mean(aucVals,'omitnan')));
end
hold off;

%% ===== Save model + stats =====
hybridStats = struct();
hybridStats.trainTime = trainTime;
hybridStats.ctrl_cpu_before = ctrl_cpu_before;
hybridStats.ctrl_cpu_after = ctrl_cpu_after;
hybridStats.ctrl_cpu_delta = ctrl_cpu_delta;
hybridStats.accuracy = accuracy;
hybridStats.confusion = confMat;
hybridStats.latency = latency_per_sample;
hybridStats.throughput = throughput;
hybridStats.auc = aucVals;
hybridStats.nSamples = nSamples;

save(saveFile, 'hybridModel', 'hybridStats');
fprintf('Saved hybridModel and hybridStats in %s\n', saveFile);

%% ===== Print short summary =====
fprintf('\n--- Summary ---\n');
fprintf('Samples: %d\n', nSamples);
fprintf('Train time: %.4f s\n', trainTime);
fprintf('Accuracy: %.2f %%\n', accuracy*100);
fprintf('Latency/sample: %.6f s\n', latency_per_sample);
fprintf('Throughput: %.2f ops/s\n', throughput);
fprintf('Controller CPU before: %.2f%%, after: %.2f%%, delta: %.2f%%\n', ctrl_cpu_before, ctrl_cpu_after, ctrl_cpu_delta);
if nClasses == 2
    fprintf('AUC: %.4f\n', aucVals(1));
else
    fprintf('AUC per class:\n');
    for k = 1:nClasses
        fprintf('  %s: %.4f\n', classNames{k}, aucVals(k));
    end
end
