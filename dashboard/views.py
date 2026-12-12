from django.shortcuts import render
from django.contrib.auth.decorators import login_required
from django.db.models import Sum

from detector.models import Dataset, BulkPrediction


def home(request):

    return render(request, 'home.html')


@login_required
def dashboard_view(request):

    datasets = Dataset.objects.filter(
        user=request.user
    )

    labelled_datasets = datasets.filter(
        has_labels=True
    )

    total_statistics = datasets.aggregate(
        total=Sum('total_transactions')
    )

    statistics = labelled_datasets.aggregate(

        genuine=Sum('genuine_transactions'),

        fraud=Sum('fraud_transactions')

    )

    total = total_statistics['total'] or 0

    genuine = statistics['genuine'] or 0

    fraud = statistics['fraud'] or 0

    labelled_transactions = genuine + fraud

    fraud_rate = (

        round(
            fraud / labelled_transactions * 100,
            4
        )

        if labelled_transactions > 0

        else 0

    )

    predictions = BulkPrediction.objects.filter(

        user=request.user,

        dataset__user=request.user

    )

    latest_results = predictions.select_related(
        'dataset'
    ).order_by('-created_at')[:5]

    context = {

        'total_transactions': total,

        'genuine_transactions': genuine,

        'fraud_transactions': fraud,

        'labelled_transactions': labelled_transactions,

        'fraud_rate': fraud_rate,

        'dataset_count': datasets.count(),

        'prediction_runs': predictions.count(),

        'latest_results': latest_results

    }

    return render(

        request,

        'dashboard.html',

        context

    )