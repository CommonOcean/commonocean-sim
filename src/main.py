__author__ = "Stefan Schaerdinger, Hanna Krasowski"
__copyright__ = "CommonOcean"
__version__ = "1.0"
__maintainer__ = "Hanna Krasowski"
__email__ = "krasowski@berkeley.edu"
__status__ = "Released"


import time
from Pipeline.SimulationIO import *
from rules.common.helper import load_yaml

def run_simulation():

    # Loading in configuration.yaml
    print("Importing simulation configuration from file...")
    config_path = os.path.dirname(os.path.abspath(__file__))  
    master_configuration = load_yaml(config_path + "/./configuration.yaml")
    
    # Creating a simulation factory
    print("Configuring simulation factory...")
    dt = float(master_configuration["general_simulator"]["dt"])
    simfac = SimulatorFactory(dt)
    sim_io = SimulationIO(simfac)  # passing a SimulatorFactory to SimulationIO
    simfac.current_configuration = master_configuration
    
    # Either importing a scenario from XML or selecting a preconfigured scenario 
    sim_io.configure_simfac_from_config_dict(current_configuration_input = master_configuration)
    
    # Generating a simulation instance
    print("Generating simulation...")
    sim = simfac.generate_scenario()
    print("Starting simulation loop...")
    # Starting the simulation
    sim.display_run()

    # Exporting the simulator
    sim_io.load_simulator(sim)
    sim_io.export_scenario(current_configuration = master_configuration)


if __name__ == '__main__':
    start_time = time.time()
    run_simulation()
