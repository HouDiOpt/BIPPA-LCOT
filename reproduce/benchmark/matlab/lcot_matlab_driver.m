function lcot_matlab_driver(work)
% Benchmark driver for the MATLAB comparators (S1/S2, bounds only).
% Reads binary inputs from WORK, times only the solver call with tic/toc and
% writes the plan and the potentials in the evaluator convention
% (raw = C + alpha + beta, alpha = -f, beta = -g).
here = fileparts(mfilename('fullpath'));
source = getenv('BIPPA_IEPPA_ROOT');
if ~isempty(source), addpath(source); end
wrappers = getenv('BIPPA_MATLAB_WRAPPERS');
if isempty(wrappers), wrappers = fullfile(here, 'wrappers'); end
p = strsplit(strtrim(fileread(fullfile(work, 'params.txt'))), newline);
method = strtrim(p{1}); m = str2double(p{2}); n = str2double(p{3});
tol = str2double(p{4}); epsilon = str2double(p{5});
if ~strcmp(method, 'ieppa')
    if ~isfolder(wrappers)
        error('MATLAB wrappers missing. Run reproduce/benchmark/matlab/make_wrappers.py.');
    end
    addpath(wrappers);
end
a = rd(work, 'a', [m, 1]); b = rd(work, 'b', [n, 1]);
C = rd(work, 'C', [m, n]); U = rd(work, 'U', [m, n]);
msg = ''; iters = NaN;
switch method
    case 'ieppa'
        opts.stoptol = tol; opts.epsilon = epsilon; opts.maxiter = 1e7; opts.printyes = 1;
        t = tic; [P, f, g, ~, info] = ieppa_2d(a, b, C, U, opts); sec = toc(t);
        alpha = -f; beta = -g; msg = char(info.msg); iters = info.iter;
    case 'dykstra'
        opts.stoptol = tol; opts.maxiter = 1e7; opts.m = m; opts.n = n;
        opts.nrmab = sqrt(norm(a)^2 + norm(b)^2);
        t = tic; [P, ~, info, Qcol, Qrow] = dykstra_lcot(a, b, C, U, epsilon, opts); sec = toc(t);
        alpha = epsilon * log(Qrow(:, 1)); beta = epsilon * log(Qcol(1, :))';
        msg = char(info.msg); iters = info.iter;
    case 'dykstra_stab'
        opts.stoptol = tol; opts.maxiter = 1e7;
        t = tic; [P, ~, info, qrow, qcol] = stabilized_dykstra_lcot(a, b, C, U, epsilon, opts); sec = toc(t);
        alpha = qrow(:, 1); beta = qcol(1, :)';
        msg = char(info.msg); iters = info.iter;
    case 'benamou'
        t = tic;
        [P, q1, q2, q3, count] = ConstrainedOT_lcot(0:m-1, 0:n-1, a, b', exp(-C / epsilon), U, epsilon, tol); %#ok<ASGLU>
        sec = toc(t);
        alpha = epsilon * log(q2(:, 1)); beta = epsilon * log(q3(1, :))';
        msg = 'stopping criterion reached'; iters = count;
    otherwise
        error('unknown method %s', method);
end
wr(work, 'P', P); wr(work, 'alpha', alpha); wr(work, 'beta', beta);
fid = fopen(fullfile(work, 'meta.txt'), 'w');
fprintf(fid, '%.17g\n%.17g\n%s\n%s\n', sec, iters, msg, ['MATLAB ' version]);
fclose(fid);
end

function x = rd(work, name, sz)
fid = fopen(fullfile(work, [name '.bin']), 'r'); x = reshape(fread(fid, prod(sz), 'double'), sz); fclose(fid);
end

function wr(work, name, x)
fid = fopen(fullfile(work, [name '.bin']), 'w'); fwrite(fid, x(:), 'double'); fclose(fid);
end
