function Z = solve_Z(X, A, lambda)
% Solve the shared ridge problem without forming an explicit inverse.
m = size(A{1}, 2);
lhs = lambda * eye(m);
rhs = zeros(m, size(X{1}, 2));
for v = 1:numel(X)
    lhs = lhs + A{v}' * A{v};
    rhs = rhs + A{v}' * X{v};
end
Z = lhs \ rhs;
end
