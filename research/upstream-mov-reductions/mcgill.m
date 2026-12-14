% Hand the fixture to the time-averaging entry point used by PQevalAudio.
args = argv();
addpath(fullfile(args{1}, 'MOV'));
fixtures = jsondecode(fileread(args{2}));
f = fixtures.(args{3});
if isfield(f, 'x')
  x = f.x;
  w = f.w;
  if isempty(x)
    % JSON carries no channel dimension for an empty matrix.
    x = w = zeros(2, 0);
  endif
  p = zeros(1, columns(x));
  q = p;
  mov_index = 7;  % AvgModDiff1B
else
  p = reshape(f.p, 1, []);
  q = reshape(f.q, 1, []);
  x = ones(2, numel(p));  % Neutral finite inputs for the unused modulation output.
  w = x;
  mov_index = 5;  % ADBB
endif
prefix = zeros(2, 24);
s.MDiff.Mt1B = [prefix, x];
s.MDiff.Mt2B = s.MDiff.Mt1B;
s.MDiff.Wt = [prefix, w];
s.PD.Pc = [zeros(1, 24), p];
s.PD.Qc = [zeros(1, 24), q];
% PQavgMOVB accepts one structure for all eleven MOVs. Fill the other fields.
filler = ones(size(s.MDiff.Wt));
s.BW.BWRef = s.BW.BWTest = filler;
s.NMR.NMRavg = s.NMR.NMRmax = filler;
s.Loud.NRef = s.Loud.NTest = filler;
s.NLoud.NL = s.EHS.EHS = filler;
mov = PQavgMOVB(s, 2, 0);
fprintf('%.17g\n', mov(mov_index));
