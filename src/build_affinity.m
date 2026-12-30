function S = build_affinity(Z)
% Threshold by the global 90th percentile, including diagonal entries.
S = Z' * Z;
S = (S + S') / 2;
S(S < prctile(S(:), 90)) = 0;
if any(S(:) < 0)
    error('Expected nonnegative adjacency after thresholding.');
end
end
