% ===% Load dataset
data = readtable('SDN_Intrusion1.csv');

% Separate features and labels
X = table2array(data(:,1:end-1));   % convert features to numeric matrix
Y = categorical(data{:,end});       % labels

% Load models
load('rfModel.mat');    % rfModel (TreeBagger)
load('lgbmModel.mat');  % lgbmModel

% Predict with RF (numeric input)
[~, rfScores] = predict(rfModel, X);

% Predict with LGBM
[~, lgbmScores] = predict(lgbmModel, X);

% Extract probability of positive class
rfProb   = rfScores(:,2);
lgbmProb = lgbmScores(:,2);

% Build meta dataset
meta_tbl = table(rfProb, lgbmProb, Y, ...
    'VariableNames', {'RF_Prob','LGBM_Prob','Label'});

% Save
writetable(meta_tbl, 'meta_dataset.csv');
fprintf('Meta dataset saved as meta_dataset.csv\n');
