"""Bind the identical read-only optics dependency used by collection entry."""
import hashlib,importlib.machinery,importlib.util,sys,types
from pathlib import Path

def bind():
 path=Path('/youngs-shared-source/cylinder_probe');init=path/'__init__.py'
 assert hashlib.sha256((path/'tactile_optics.py').read_bytes()).hexdigest()=='f65bbdbce7c1beafd302bee6958487339ae2b371b935050a71909958cffa5153'
 if init.exists():
  spec=importlib.util.spec_from_file_location('cylinder_probe',init,submodule_search_locations=[str(path)])
  package=importlib.util.module_from_spec(spec);sys.modules['cylinder_probe']=package;spec.loader.exec_module(package)
 else:
  package=types.ModuleType('cylinder_probe');package.__path__=[str(path)];package.__package__='cylinder_probe'
  package.__spec__=importlib.machinery.ModuleSpec('cylinder_probe',loader=None,is_package=True);sys.modules['cylinder_probe']=package
 bind_projection(Path('/youngs-shared-source/dependencies/pilot/sim/fem_projection.py'))

def bind_projection(path):
 import importlib.abc
 path=Path(path)
 assert hashlib.sha256(path.read_bytes()).hexdigest()=='92192ede9f0ad9ddb226f3f83a6138cf54e185b12bc1882d540a761c8b1ad2eb'
 existing=sys.modules.get('sim.fem_projection')
 if existing is not None:
  assert hashlib.sha256(Path(existing.__file__).read_bytes()).hexdigest()=='92192ede9f0ad9ddb226f3f83a6138cf54e185b12bc1882d540a761c8b1ad2eb'
  return
 class OriginalProjection(importlib.abc.MetaPathFinder):
  def find_spec(self,fullname,path_=None,target=None):
   if fullname=='sim.fem_projection':return importlib.util.spec_from_file_location(fullname,path)
   return None
 sys.meta_path.insert(0,OriginalProjection())
