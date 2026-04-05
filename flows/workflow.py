from prefect import flow, task, get_run_logger
import subprocess
import os

@task(log_prints=True)
def run_task(script_name):
    logger = get_run_logger()
    script_path = os.path.join(os.path.dirname(__file__), 'tasks', script_name)

    try:
        result = subprocess.run(
            ['python', script_path],
            capture_output=True,
            text=True,
            cwd=os.path.dirname(__file__)
        )

        if result.returncode == 0:
            if result.stdout.strip():
                logger.info(f"[{script_name}] logs:\n{result.stdout}")
            logger.info(f"Successfully executed {script_name}")
        else:
            logger.error(f"Error in {script_name}:\n{result.stderr}")
        print(result.stdout)
        print(result.stderr)
    except Exception as e:
        logger.error(f"Failed to execute {script_name}: {str(e)}")
    return 0


@flow
def main_flow():
    data1 = run_task("BasicStats.py")
    data2 = run_task("Binning.py", wait_for=[data1])
    data3 = run_task("PearsonCorrelation.py", wait_for=[data2])
    data4 = run_task("EDA.py", wait_for=[data3])


if __name__ == "__main__":
    main_flow.serve(
        name="heart-disease-ds-workflow",
        tags=["healthcare", "heart-disease", "datascience"],
        parameters={},
        interval=30
    )