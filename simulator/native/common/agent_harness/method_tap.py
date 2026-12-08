"""Passive method observation safe under later class-level decoration."""
from functools import wraps


def observe_methods(instance, observers, *, class_level=False):
    """Call observers after the unchanged method and preserve return values.

    Class taps see calls forwarded by a later calibration decorator. Instance
    taps would shadow such a decorator and silently change teacher behavior.
    Later source decorations are retained on close; the embedded tap becomes
    inert. Other instances of the class are never observed.
    """
    owner=type(instance) if class_level else instance
    patches=[];active=True
    for name,observer in observers.items():
        inherited=name not in vars(owner);original=getattr(owner,name)
        if class_level:
            @wraps(original)
            def wrapped(self,*args,_original=original,_observer=observer,**kwargs):
                value=_original(self,*args,**kwargs)
                if active and self is instance:_observer(*args,**kwargs)
                return value
        else:
            @wraps(original)
            def wrapped(*args,_original=original,_observer=observer,**kwargs):
                value=_original(*args,**kwargs)
                if active:_observer(*args,**kwargs)
                return value
        setattr(owner,name,wrapped);patches.append((name,original,wrapped,inherited))
    def close():
        nonlocal active
        active=False
        for name,original,wrapped,inherited in reversed(patches):
            if getattr(owner,name) is wrapped:
                if inherited:delattr(owner,name)
                else:setattr(owner,name,original)
    return close
