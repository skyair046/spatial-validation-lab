function out = snow(precip, temp, params, initial)
%SNOW Daily HBV-style snow routine, one row per day (no initial-state row).
%   OUT = SNOW(P, T, [TT CFMAX SFCF CWH CFR], [solid0 liquid0])
%   Output columns: solid, retained liquid, release to soil, melt, refreeze.
%   Units: mm water equivalent, degrees Celsius, daily time steps.

    if nargin < 3, params = [0 2 1 0.10 0.05]; end
    if nargin < 4, initial = [0 0]; end
    if ~isvector(precip) || ~isvector(temp) || isempty(precip) || numel(precip) ~= numel(temp)
        error('Expected non-empty, equal length weather vectors.')
    end
    if numel(params) ~= 5 || numel(initial) ~= 2
        error('Expected five parameters and two initial stores.')
    end
    values = [precip(:); temp(:); params(:); initial(:)];
    if any(~isfinite(values)) || any(precip(:) < 0) || any(params(2:end) < 0) || any(initial(:) < 0)
        error('Invalid forcing, parameters or stores.')
    end
    tt = params(1); cfmax = params(2); sfcf = params(3);
    cwh = params(4); cfr = params(5);
    solid = initial(1); liquid = initial(2);
    if liquid > solid * cwh, error('Liquid exceeds initial capacity.'); end
    out = zeros(numel(precip), 5);
    for i = 1:numel(precip)
        melt = 0; freeze = 0;
        if temp(i) < tt
            solid = solid + precip(i) * sfcf;
            freeze = min(cfr * cfmax * (tt - temp(i)), liquid);
            solid = solid + freeze;
            liquid = liquid - freeze;
        else
            melt = min(cfmax * (temp(i) - tt), solid);
            solid = solid - melt;
            liquid = liquid + melt + precip(i);
        end
        bound = cwh * solid;
        release = max(0, liquid - bound);
        liquid = min(bound, liquid);
        out(i,:) = [solid liquid release melt freeze];
    end
end
