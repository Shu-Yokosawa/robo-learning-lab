PYTHON ?= python3
VERSION := $(shell cat .python-version)
VENV_PYTHON := .venv/bin/python

.PHONY: setup check

# The development harness has no dependencies outside the standard library.
setup:
	@test "$$($(PYTHON) -I -c 'import platform; print(platform.python_version())')" = "$(VERSION)" || \
		{ echo "Python $(VERSION) required. Set PYTHON to its executable."; exit 1; }
	@test -x $(VENV_PYTHON) || $(PYTHON) -I -m venv --without-pip .venv
	@$(VENV_PYTHON) -I -c 'import sys, platform; sys.exit(0 if sys.prefix != sys.base_prefix and platform.python_version() == "$(VERSION)" else "Check .venv and .python-version")'

check: setup
	$(VENV_PYTHON) -I -m unittest discover -s tests -v

SIM := .venv-libero/bin
RUN ?= artifacts/libero/spatial-00

.PHONY: libero-setup libero-run libero-replay
libero-setup: setup
	@test -x $(SIM)/python || $(PYTHON) -I -m venv .venv-libero
	$(SIM)/python -m pip install uv==0.14.0
	UV_CACHE_DIR=.local/uv-cache UV_CONCURRENT_DOWNLOADS=3 $(SIM)/uv pip install \
		--python $(SIM)/python --torch-backend cpu -r requirements/libero.txt
	$(SIM)/python src/lab/libero_assets.py

libero-run:
	$(SIM)/python src/lab/libero_run.py run "$(RUN)" < /dev/null

libero-replay:
	$(SIM)/python src/lab/libero_run.py replay "$(RUN)" < /dev/null

PREDICTION ?= artifacts/smolvla/initial.json
LOOP ?= artifacts/smolvla/loop-01
COUNT ?= 1
MOCK_RUN ?= artifacts/rua/mock-01
RECOVERY ?= artifacts/rua/recovery-01
SUITE ?= artifacts/rua/suite-01
STATES ?= 0 1 2 3 4
HOLDOUT ?= artifacts/holdout-01
CHALLENGE ?= artifacts/challenge-01
REOBSERVE ?= artifacts/reobserve-01
REOBSERVE_FRONT ?= artifacts/reobserve-front-01
COOKIE_HOLDOUT ?= artifacts/cookie-holdout-01
TRACK_PLATE ?= artifacts/track-plate-01
TRACK_SMOOTH ?= artifacts/track-smooth-01
TRACK_CONTROL ?= artifacts/track-control-01
REGRASP ?= artifacts/regrasp-01
REGRASP_PLACE ?= artifacts/regrasp-place-01
REGRASP_HOLDOUT ?= artifacts/regrasp-holdout-01
WAIT_MODE ?= selective
WAIT_HOLDOUT ?= artifacts/wait-holdout-01
GRASP_FAULTS ?= artifacts/grasp-faults-01
GRASP_HEIGHT ?= artifacts/grasp-height-01
DROP_RECOVERY ?= artifacts/drop-recovery-01
APPROACH_RELEASE ?= artifacts/approach-release-01
APPROACH_HOLDOUT ?= artifacts/approach-holdout-01
RIM_ASSIST ?= artifacts/rim-assist-01
PLACEMENT_TRIAL ?= final
PLACEMENT_REFINE ?= artifacts/placement-refine-03
PLACEMENT_HOLDOUT ?= artifacts/placement-holdout-01
WAIT_REGRASP ?= artifacts/wait-$(if $(filter wait,$(WAIT_MODE)),regrasp,$(WAIT_MODE))-01

.PHONY: smolvla-setup smolvla-infer rua-mock
smolvla-setup: libero-setup
	UV_CACHE_DIR=.local/uv-cache $(SIM)/uv pip install --python $(SIM)/python -r requirements/smolvla.txt
	$(SIM)/python src/lab/smolvla.py setup

smolvla-infer:
	$(SIM)/python src/lab/smolvla.py infer "$(RUN)" --output "$(PREDICTION)"

.PHONY: smolvla-loop smolvla-resume smolvla-review
smolvla-loop:
	$(SIM)/python -u src/lab/closed_loop.py "$(LOOP)" --count "$(COUNT)" < /dev/null

smolvla-resume:
	$(SIM)/python -u src/lab/closed_loop.py "$(LOOP)" --count "$(COUNT)" --resume < /dev/null

smolvla-review:
	$(SIM)/python src/lab/smolvla_review.py "$(LOOP)"

rua-mock:
	$(SIM)/python src/lab/rua.py "$(MOCK_RUN)" < /dev/null

.PHONY: rua-vision-setup rua-recovery rua-release-check
rua-vision-setup:
	$(SIM)/python src/lab/rua_vision.py

rua-recovery:
	$(SIM)/python -u src/lab/recovery.py "$(RECOVERY)" "$(LOOP)/state-2" < /dev/null

rua-release-check:
	$(SIM)/python -u src/lab/release_check.py "$(RECOVERY)" < /dev/null

.PHONY: rua-suite rua-suite-review
rua-suite:
	$(SIM)/python -u src/lab/recovery_suite.py "$(SUITE)" --states $(STATES) < /dev/null

rua-suite-review:
	$(SIM)/python src/lab/recovery_suite.py "$(SUITE)" --review "$(LOOP)"

.PHONY: holdout holdout-resume holdout-review
holdout:
	$(SIM)/python -u src/lab/holdout.py "$(HOLDOUT)" < /dev/null

holdout-resume:
	$(SIM)/python -u src/lab/holdout.py "$(HOLDOUT)" --resume < /dev/null

holdout-review:
	$(SIM)/python -u src/lab/holdout.py "$(HOLDOUT)" --review

.PHONY: challenge challenge-resume challenge-review challenge-faults
challenge:
	$(SIM)/python -u src/lab/challenge.py "$(CHALLENGE)" < /dev/null

challenge-resume:
	$(SIM)/python -u src/lab/challenge.py "$(CHALLENGE)" --resume < /dev/null

challenge-review:
	$(SIM)/python -u src/lab/challenge.py "$(CHALLENGE)" --review

challenge-faults:
	$(SIM)/python -u src/lab/fault_replay.py "$(CHALLENGE)" < /dev/null

.PHONY: rua-reobserve rua-reobserve-front rua-reobserve-review
rua-reobserve:
	$(SIM)/python -u src/lab/reobserve.py "$(REOBSERVE)" < /dev/null

rua-reobserve-front:
	$(SIM)/python -u src/lab/reobserve.py "$(REOBSERVE_FRONT)" --front < /dev/null

rua-reobserve-review:
	$(SIM)/python -u src/lab/reobserve.py "$(REOBSERVE)" --review "$(CHALLENGE)"
	$(SIM)/python -u src/lab/reobserve.py "$(REOBSERVE_FRONT)" --review "$(CHALLENGE)"

.PHONY: cookie-holdout cookie-holdout-resume cookie-holdout-review
cookie-holdout:
	$(SIM)/python -u src/lab/cookie_holdout.py "$(COOKIE_HOLDOUT)" < /dev/null

cookie-holdout-resume:
	$(SIM)/python -u src/lab/cookie_holdout.py "$(COOKIE_HOLDOUT)" --resume < /dev/null

cookie-holdout-review:
	$(SIM)/python -u src/lab/cookie_holdout.py "$(COOKIE_HOLDOUT)" --review

.PHONY: track-plate track-plate-review track-smooth track-smooth-review track-control track-control-review
track-plate:
	$(SIM)/python -u src/lab/track_plate.py "$(TRACK_PLATE)" < /dev/null

track-plate-review:
	$(SIM)/python -u src/lab/track_plate.py "$(TRACK_PLATE)" --review "$(COOKIE_HOLDOUT)"

track-smooth:
	$(SIM)/python -u src/lab/track_plate.py "$(TRACK_SMOOTH)" --smooth < /dev/null

track-smooth-review:
	$(SIM)/python -u src/lab/track_plate.py "$(TRACK_SMOOTH)" --review "$(COOKIE_HOLDOUT)"

track-control:
	$(SIM)/python -u src/lab/track_plate.py "$(TRACK_CONTROL)" --smooth --fixed-center < /dev/null

track-control-review:
	$(SIM)/python -u src/lab/track_plate.py "$(TRACK_CONTROL)" --review "$(COOKIE_HOLDOUT)"

.PHONY: rua-regrasp rua-regrasp-review rua-regrasp-place rua-regrasp-place-review rua-regrasp-screen
rua-regrasp:
	$(SIM)/python -u src/lab/regrasp.py "$(REGRASP)" < /dev/null

rua-regrasp-review:
	$(SIM)/python -u src/lab/regrasp_review.py "$(REGRASP)" "$(COOKIE_HOLDOUT)"

rua-regrasp-place:
	$(SIM)/python -u src/lab/regrasp.py "$(REGRASP_PLACE)" --place < /dev/null

rua-regrasp-place-review:
	$(SIM)/python -u src/lab/regrasp_review.py "$(REGRASP_PLACE)" "$(COOKIE_HOLDOUT)"

rua-regrasp-screen:
	$(SIM)/python -u src/lab/regrasp_review.py "$(REGRASP)-screen" "$(COOKIE_HOLDOUT)" --screen

.PHONY: regrasp-holdout regrasp-holdout-resume regrasp-holdout-review
regrasp-holdout:
	$(SIM)/python -u src/lab/regrasp_holdout.py "$(REGRASP_HOLDOUT)" < /dev/null

regrasp-holdout-resume:
	$(SIM)/python -u src/lab/regrasp_holdout.py "$(REGRASP_HOLDOUT)" --resume < /dev/null

regrasp-holdout-review:
	$(SIM)/python -u src/lab/regrasp_holdout_review.py "$(REGRASP_HOLDOUT)"

.PHONY: wait-regrasp wait-regrasp-resume wait-regrasp-review
wait-regrasp:
	$(SIM)/python -u src/lab/wait_regrasp.py "$(WAIT_REGRASP)" --mode "$(WAIT_MODE)" < /dev/null

wait-regrasp-resume:
	$(SIM)/python -u src/lab/wait_regrasp.py "$(WAIT_REGRASP)" --mode "$(WAIT_MODE)" --resume < /dev/null

wait-regrasp-review:
	$(SIM)/python -u src/lab/wait_regrasp_review.py "$(WAIT_REGRASP)" "$(COOKIE_HOLDOUT)" "$(REGRASP_PLACE)" "$(REGRASP_HOLDOUT)" --mode "$(WAIT_MODE)"

.PHONY: wait-holdout wait-holdout-resume wait-holdout-review
wait-holdout:
	$(SIM)/python -u src/lab/wait_holdout.py "$(WAIT_HOLDOUT)" < /dev/null

wait-holdout-resume:
	$(SIM)/python -u src/lab/wait_holdout.py "$(WAIT_HOLDOUT)" --resume < /dev/null

wait-holdout-review:
	$(SIM)/python -u src/lab/wait_holdout_review.py "$(WAIT_HOLDOUT)"

.PHONY: grasp-faults grasp-faults-resume grasp-faults-review
grasp-faults:
	$(SIM)/python -u src/lab/grasp_faults.py "$(GRASP_FAULTS)" < /dev/null

grasp-faults-resume:
	$(SIM)/python -u src/lab/grasp_faults.py "$(GRASP_FAULTS)" --resume < /dev/null

grasp-faults-review:
	$(SIM)/python -u src/lab/grasp_faults_review.py "$(GRASP_FAULTS)" "$(WAIT_HOLDOUT)"

.PHONY: grasp-height grasp-height-resume grasp-height-review
grasp-height:
	$(SIM)/python -u src/lab/grasp_faults.py "$(GRASP_HEIGHT)" --height < /dev/null

grasp-height-resume:
	$(SIM)/python -u src/lab/grasp_faults.py "$(GRASP_HEIGHT)" --height --resume < /dev/null

grasp-height-review:
	$(SIM)/python -u src/lab/grasp_faults_review.py "$(GRASP_HEIGHT)" "$(WAIT_HOLDOUT)" --height

.PHONY: drop-recovery drop-recovery-review
drop-recovery:
	HF_HUB_OFFLINE=1 $(SIM)/python -u src/lab/drop_recovery.py "$(DROP_RECOVERY)" < /dev/null

drop-recovery-review:
	$(SIM)/python -u src/lab/drop_review.py "$(DROP_RECOVERY)" "$(GRASP_FAULTS)" "$(WAIT_HOLDOUT)" \
		--controls "$(COOKIE_HOLDOUT)" "$(REGRASP_HOLDOUT)" "$(GRASP_HEIGHT)"

.PHONY: approach-release approach-release-review
approach-release:
	HF_HUB_OFFLINE=1 $(SIM)/python -u src/lab/approach_release.py "$(APPROACH_RELEASE)" < /dev/null

approach-release-review:
	$(SIM)/python -u src/lab/approach_review.py "$(APPROACH_RELEASE)" "$(DROP_RECOVERY)"

.PHONY: approach-holdout approach-holdout-resume approach-holdout-review
approach-holdout:
	HF_HUB_OFFLINE=1 $(SIM)/python -u src/lab/approach_holdout.py "$(APPROACH_HOLDOUT)" < /dev/null

approach-holdout-resume:
	HF_HUB_OFFLINE=1 $(SIM)/python -u src/lab/approach_holdout.py "$(APPROACH_HOLDOUT)" --resume < /dev/null

approach-holdout-review:
	$(SIM)/python -u src/lab/approach_holdout_review.py "$(APPROACH_HOLDOUT)" "$(WAIT_HOLDOUT)"

.PHONY: rim-assist rim-assist-review
rim-assist:
	HF_HUB_OFFLINE=1 $(SIM)/python -u src/lab/rim_assist.py "$(RIM_ASSIST)" < /dev/null

rim-assist-review:
	$(SIM)/python -u src/lab/rim_review.py "$(RIM_ASSIST)" "$(APPROACH_HOLDOUT)"

.PHONY: placement-refine placement-refine-review
placement-refine:
	HF_HUB_OFFLINE=1 $(SIM)/python -u src/lab/placement_refine.py "$(PLACEMENT_REFINE)" --trial "$(PLACEMENT_TRIAL)" < /dev/null

placement-refine-review:
	$(SIM)/python -u src/lab/placement_review.py "$(PLACEMENT_REFINE)" "$(RIM_ASSIST)"

.PHONY: placement-holdout placement-holdout-resume placement-holdout-review
placement-holdout placement-holdout-resume:
	HF_HUB_OFFLINE=1 $(SIM)/python -u src/lab/placement_holdout.py "$(PLACEMENT_HOLDOUT)" $(if $(filter placement-holdout-resume,$@),--resume) < /dev/null

placement-holdout-review:
	$(SIM)/python -u src/lab/placement_holdout_review.py "$(PLACEMENT_HOLDOUT)"
