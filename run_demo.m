function results = run_demo(file, k, m, lambda, seeds)
% run_demo() uses two synthetic views. For real data pass file, k, m, lambda.
src = fullfile(fileparts(mfilename('fullpath')), 'src');
oldPath = path;
restore = onCleanup(@() path(oldPath));
addpath(src);
if nargin == 0
    stream = RandStream('mt19937ar','Seed',5489);
    y = repelem((0:2)', 30);
    centers = eye(3);
    base = centers(:,y+1);
    X = {base + 0.1 * randn(stream, 3, numel(y)), ...
        [base; base] + 0.12 * randn(stream, 6, numel(y))};
    k = 3; m = 9; lambda = 0.01;
else
    assert(nargin >= 4, 'Provide file, k, m, lambda and optionally seeds.');
    data = load(file, 'X', 'Y');
    y = data.Y(:);
    X = data.X;
    assert(iscell(X) && isnumeric(y), 'Expected cell X and numeric Y.');
    for v = 1:numel(X)
        if size(X{v}, 2) ~= numel(y)
            assert(size(X{v}, 1) == numel(y), 'View size does not match Y.');
            X{v} = X{v}';
        end
    end
end
if nargin < 5
    seeds = [17 42 73];
end
validateattributes(seeds, {'numeric'}, {'vector','nonempty','integer','nonnegative'});
results = table(seeds(:), 'VariableNames', {'Seed'});
values = zeros(numel(seeds), 3);
for r = 1:numel(seeds)
    pred = cluster_views(X, k, m, lambda, seeds(r));
    scores = cluster_scores(y, pred);
    values(r,:) = [scores.ACC, scores.NMI, scores.PairF1];
end
results = [results array2table(values, 'VariableNames', {'ACC','NMI','PairF1'})];
disp(results)
fprintf('Mean ACC %.4f | NMI %.4f | PairF1 %.4f\n', mean(values, 1));
fprintf('Std  ACC %.4f | NMI %.4f | PairF1 %.4f\n', std(values, 0, 1));
end
