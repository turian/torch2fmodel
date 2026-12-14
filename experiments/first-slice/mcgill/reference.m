% Read only the synthetic reference. The full driver compares the file to itself.
% Run from the unedited archive's PQevalAudio directory, with the WAV shim on path.
addpath(genpath(pwd));
filename = getenv('SLICE_WAV');
wav = PQwavFilePar(filename);
assert(wav.Fs == 48000 && wav.Nchan == 2);
bounds = PQdataBoundary(wav, wav.Nchan, 0, wav.Nframe);
printf('SLICE_BOUNDS %d %d\n', bounds(1), bounds(2));

if strcmp(getenv('SLICE_DRIVER'), 'full')
  global MOVC PQopt;
  PQevalAudio(filename, filename);
  assert(PQopt.DataBounds == 1 && PQopt.DelayOverlap == 1);
  assert(PQopt.EndMin == 1024 && PQopt.Ni == 1);
  printf('SLICE_COLUMNS %d %d\n', columns(MOVC.PD.Pc), columns(MOVC.MDiff.Mt1B));
endif
