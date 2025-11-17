#script for generating result videos for multiple scenarios
#example: sh multi_viz.sh Florida - generates output videos for all scenarios at the location Florida
DATA_PATH=../../scenarios/05_21_MarineCadastre
OUT_PATH=viz/

shopt -s nullglob
for f in *.xml
do
  echo "Generating viz for scenario $f"
  base=${f%.xml}
	python -m solution_viz.py --output_path $OUT_PATH --input_path ${DATA_PATH}/"str('$1')"/ --scenario "str('$base')"
done