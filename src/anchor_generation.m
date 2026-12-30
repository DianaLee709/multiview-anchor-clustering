function A = anchor_generation(X, m)
% X is features by samples. Keep the thesis's independent per-view anchors.
[~, C] = kmeans(double(X'), m, 'MaxIter', 100, 'Replicates', 10);
A = C';
end
