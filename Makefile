PY := .venv/bin/python
PYTEST := .venv/bin/pytest

.PHONY: check smoke viz test test-infra lesson1 lesson2 lesson3 lesson4 lesson5 lesson6 clean

check:            ## verify the install on this machine
	$(PY) -m hand_policy.scripts.check_install

smoke:            ## random rollout + observation stats (Lesson 1 test)
	$(PY) -m hand_policy.scripts.random_rollout --num-envs 8 --steps 100

viz:              ## render a random-action rollout to runs/viz/random.mp4
	$(PY) -m hand_policy.eval.visualize --steps 200

test:             ## everything except the slow (GPU / download) tests
	$(PYTEST) hand_policy/tests -m "not slow" -q

test-infra:       ## should pass today
	$(PYTEST) hand_policy/tests/test_infra.py -q

lesson1: ; $(PYTEST) hand_policy/tests/test_lesson1.py -q
lesson2: ; $(PYTEST) hand_policy/tests/test_lesson2.py -q
lesson3: ; $(PYTEST) hand_policy/tests/test_lesson3.py -q
lesson4: ; $(PYTEST) hand_policy/tests/test_lesson4.py -q
lesson5: ; $(PYTEST) hand_policy/tests/test_lesson5.py -q
lesson6: ; $(PYTEST) hand_policy/tests/test_lesson6.py -q

clean:            ## drop compile caches (NOT runs/ or data/)
	rm -rf .jax_cache .pytest_cache
	find . -name __pycache__ -type d -exec rm -rf {} +
