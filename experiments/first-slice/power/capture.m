% Run the original v1r0 power routine on exact signed PCM-count operands.
root = getenv('MCGILL_SOURCE');
addpath(fullfile(root, 'CB'), fullfile(root, 'Misc'));
frame = dlmread(getenv('POWER_INPUT')).';
assert(isequal(size(frame), [1 2048]));
power = PQDFTFrame(frame);
assert(isequal(size(power), [1 1025]) && all(isfinite(power)));
fid = fopen(getenv('POWER_OUTPUT'), 'wb', 'ieee-le');
assert(fid >= 0 && fwrite(fid, power, 'double') == 1025);
assert(fclose(fid) == 0);
