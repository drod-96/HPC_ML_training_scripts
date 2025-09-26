import os
import shutil

def copy_trained_models_from(source_folder, destination_folder):
  for s, r, f in os.walk(source_folder):
      if len(f) > 1:
          folders_splitted = s.split(os.sep)
          destination_cluster_folder = os.path.join(destination_folder, folders_splitted[-1])
          for fl in f:
              splitted = fl.split('.')
              if splitted[-1] in ['csv', 'h5', 'npy']:
                  source_file = os.path.join(s, fl)
                  if not os.path.isdir(destination_cluster_folder):
                      os.makedirs(destination_cluster_folder)
                  destination_file = os.path.join(destination_cluster_folder, fl)
                  shutil.copy(source_file, destination_file)

copy_trained_models_from('cluster_set_1_files', 'copied_cluster_set_1_files')
copy_trained_models_from('cluster_set_2_files', 'copied_cluster_set_2_files')
