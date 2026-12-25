# bash run.sh <run> <v4|m4|v3> <checkpoint.pth> [device]
# Reads the four facetest.py stacks of out/<run>/ft with one reader, both directions.
r=$1; m=$2; c=$3; dev=${4:-cuda}
for s in snap blank alone slide; do for d in forward reverse; do t=out/$r/ft/${s}_${m}_$d.tif
[ -f $t ] || python -m vesuvius.ink_detection.inference.infer out/$r/ft/$s.zarr $c $t --overlap 0.5 --blend-mode hann --batch-size 2 --device $dev --direction $d --layer-start 31 --layer-end 48 > $t.log 2>&1 || echo "Error $t"
done; done
