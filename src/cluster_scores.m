function scores = cluster_scores(truth, pred)
% Permutation-invariant ACC, arithmetic-mean normalized MI and pair F1.
validateattributes(truth, {'numeric'}, {'vector','real','nonempty','finite'});
validateattributes(pred, {'numeric'}, {'vector','real','finite','numel',numel(truth)});
[~, ~, a] = unique(truth(:));
[~, ~, b] = unique(pred(:));
C = accumarray([a b], 1);
n = sum(C(:));
% Each match specifies (true row, predicted column). No inverse is needed.
pairs = matchpairs(C, 0, 'max');
matched = sub2ind(size(C), pairs(:,1), pairs(:,2));
scores.ACC = sum(C(matched)) / n;
P = C / n;
p = sum(P, 2);
q = sum(P, 1);
expected = p * q;
nz = P > 0;
mi = sum(P(nz) .* log(P(nz) ./ expected(nz)));
den = -sum(p .* log(p)) - sum(q .* log(q));
if den == 0
    scores.NMI = 1;
else
    scores.NMI = 2 * mi / den;
end
choose2 = @(x) sum(x(:) .* (x(:) - 1)) / 2;
pairCount = choose2(sum(C,2)) + choose2(sum(C,1));
if pairCount == 0
    scores.PairF1 = 1;
else
    scores.PairF1 = 2 * choose2(C) / pairCount;
end
end
