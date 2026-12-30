function [pred, Z] = cluster_views(X, k, m, lambda, seed)
% Unsupervised fit. X{v} is a d_v by n matrix, k is supplied by the caller.
% No ground truth is used to pick a k-means run or a parameter setting.
assert(iscell(X) && ~isempty(X), 'Expected at least one view.');
n = size(X{1}, 2);
validateattributes(k, {'numeric'}, {'scalar','integer','>=',2,'<',n});
validateattributes(m, {'numeric'}, {'scalar','integer','>=',k,'<=',n});
validateattributes(lambda, {'numeric'}, {'scalar','real','finite','positive'});
oldState = rng;
restore = onCleanup(@() rng(oldState));
rng(seed, 'twister');
A = cell(size(X));
for v = 1:numel(X)
    validateattributes(X{v}, {'numeric'}, {'2d','real','finite','nonempty','ncols',n});
    F = double(X{v});
    lo = min(F, [], 2);
    X{v} = (F - lo) ./ (max(F, [], 2) - lo + eps);
    A{v} = anchor_generation(X{v}, m);
end
Z = solve_Z(X, A, lambda);
S = build_affinity(Z);
invRoot = 1 ./ sqrt(sum(S, 2) + 1e-10);
L = eye(n) - (invRoot .* S) .* invRoot';
L = (L + L') / 2;
if n <= 300
    [V, d] = eig(L, 'vector');
    [~, order] = sort(d);
    U = V(:, order(1:k));
else
    [U, ~, flag] = eigs(L, k, 'smallestreal');
    assert(flag == 0, 'Spectral decomposition failed to converge.');
end
U = U ./ max(vecnorm(U, 2, 2), eps);
% Replicates are selected using within-cluster distances only.
pred = kmeans(U, k, 'MaxIter', 100, 'Replicates', 50);
end
