from django.contrib import admin
from django.urls import path
from slr_app import views

urlpatterns = [
    path('admin/', admin.site.urls),
    path('', views.predict_slr_csv, name='predict_slr_csv'),
]