% Independent public McGill primitives on silence and two known-power spectra.
root = getenv('MCGILL_SOURCE');
addpath(fullfile(root, 'CB'), fullfile(root, 'Misc'));
[n, center] = PQCB('Basic');
gain = PQWOME(linspace(0, 24000, 1025));
noise = PQIntNoise(center);
fid = fopen(getenv('EXCITATION_ROWS'), 'at');
assert(fid >= 0 && n == 109);
for bin = [-1, 197, 198]
    power = zeros(1, 1025);
    if bin >= 0
        power(bin + 1) = 1024;
    end
    weighted = gain .* power;
    grouped = PQgroupCB(weighted, 'Basic');
    pitch = grouped + noise;
    fields = {weighted, grouped, pitch, PQspreadCB(pitch, 'Basic')};
    for k = 1:length(fields)
        fprintf(fid, 'single %d %d', bin, k);
        fprintf(fid, ' %.17g', fields{k});
        fprintf(fid, '\n');
    end
end
% Supply unit power *after* ear weighting to expose the complete grouping map.
% The first row is the separately measured response to zero weighted power.
for bin = -1:1024
    weighted = zeros(1, 1025);
    if bin >= 0
        weighted(bin + 1) = 1;
    end
    fprintf(fid, 'basis %d', bin);
    fprintf(fid, ' %.17g', PQgroupCB(weighted, 'Basic'));
    fprintf(fid, '\n');
end
assert(fclose(fid) == 0);
