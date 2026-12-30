function run_tests()
oldPath = path;
restore = onCleanup(@() path(oldPath));
root = fileparts(fileparts(mfilename('fullpath')));
addpath(root, fullfile(root,'src'));
a = [1 1 2 2 3 3];
s = cluster_scores(a, [2;2;3;3;1;1]);
assert(s.ACC == 1 && abs(s.NMI-1) < 1e-12 && s.PairF1 == 1);
s = cluster_scores([0 0 8 8], [7 5 7 5]);
assert(s.ACC == .5 && abs(s.NMI) < 1e-12 && s.PairF1 == 0);
s = cluster_scores(a, ones(6,1));
assert(abs(s.ACC - 1/3) < 1e-12);
X = {eye(3), 2*eye(3)};
Z = solve_Z(X, X, 1);
assert(norm(Z - (5/6)*eye(3), 'fro') < 1e-12);
state = rng;
T = run_demo();
assert(isequal(state,rng) && isequal(T,run_demo()));
assert(all(isfinite(T{:,2:4}), 'all'));
disp('All tests passed.');
end
